using System.Data;
using System.Text.Json;
using Microsoft.Data.SqlClient;

namespace LocalRag;

/// <summary>
/// Stores text chunks and their embeddings in the user's local SQL Server 2025
/// LocalDB instance. Search uses exact cosine distance, which is appropriate
/// for the small first-phase corpus.
/// </summary>
public sealed class SqlVectorStore
{
    private readonly string _connectionString;
    private readonly string _databaseName;
    private readonly string _embeddingModel;
    private readonly int _vectorDimensions;

    public SqlVectorStore(RagOptions options)
    {
        var builder = new SqlConnectionStringBuilder(options.ConnectionString);
        _connectionString = builder.ConnectionString;
        _databaseName = builder.InitialCatalog;
        _embeddingModel = options.EmbeddingModel;
        _vectorDimensions = options.VectorDimensions;
    }

    /// <summary>
    /// Creates the configured database and the small set of tables on first use.
    /// It also refuses to mix vectors from different embedding models.
    /// </summary>
    public async Task InitializeAsync(CancellationToken cancellationToken = default)
    {
        await EnsureDatabaseExistsAsync(cancellationToken);

        await using var connection = new SqlConnection(_connectionString);
        await connection.OpenAsync(cancellationToken);

        var createTablesSql = $"""
            IF OBJECT_ID(N'dbo.RagChunks', N'U') IS NULL
            BEGIN
                CREATE TABLE dbo.RagChunks
                (
                    ChunkId UNIQUEIDENTIFIER NOT NULL PRIMARY KEY,
                    SourcePath NVARCHAR(2048) NOT NULL,
                    ChunkIndex INT NOT NULL,
                    ChunkText NVARCHAR(MAX) NOT NULL,
                    Embedding VECTOR({_vectorDimensions}) NOT NULL,
                    CreatedAt DATETIME2(0) NOT NULL
                        CONSTRAINT DF_RagChunks_CreatedAt DEFAULT SYSUTCDATETIME()
                );
            END;

            IF OBJECT_ID(N'dbo.RagConfiguration', N'U') IS NULL
            BEGIN
                CREATE TABLE dbo.RagConfiguration
                (
                    SettingName NVARCHAR(100) NOT NULL PRIMARY KEY,
                    SettingValue NVARCHAR(4000) NOT NULL
                );
            END;
            """;

        await using (var command = new SqlCommand(createTablesSql, connection))
        {
            await command.ExecuteNonQueryAsync(cancellationToken);
        }

        await VerifyStoredSettingAsync(
            connection,
            "EmbeddingModel",
            _embeddingModel,
            cancellationToken);
        await VerifyStoredSettingAsync(
            connection,
            "VectorDimensions",
            _vectorDimensions.ToString(),
            cancellationToken);
    }

    /// <summary>
    /// Replaces all indexed chunks for one file in a single transaction.
    /// If one insert fails, the previous version of that file remains intact.
    /// </summary>
    public async Task ReplaceDocumentChunksAsync(
        string sourcePath,
        IReadOnlyList<string> chunks,
        IReadOnlyList<float[]> embeddings,
        CancellationToken cancellationToken = default)
    {
        if (chunks.Count != embeddings.Count)
        {
            throw new ArgumentException(
                "Each chunk must have exactly one embedding.");
        }

        for (var index = 0; index < embeddings.Count; index++)
        {
            if (embeddings[index].Length != _vectorDimensions)
            {
                throw new ArgumentException(
                    $"Embedding {index} has {embeddings[index].Length} dimensions; "
                    + $"the database expects {_vectorDimensions}.",
                    nameof(embeddings));
            }
        }

        if (sourcePath.Length > 2048)
        {
            throw new ArgumentException(
                "The source file path is longer than the database column allows.",
                nameof(sourcePath));
        }

        await using var connection = new SqlConnection(_connectionString);
        await connection.OpenAsync(cancellationToken);
        await using var transaction =
            (SqlTransaction)await connection.BeginTransactionAsync(cancellationToken);

        await using (var deleteCommand = new SqlCommand(
            "DELETE FROM dbo.RagChunks WHERE SourcePath = @SourcePath;",
            connection,
            transaction))
        {
            deleteCommand.Parameters.Add(
                "@SourcePath",
                SqlDbType.NVarChar,
                2048).Value = sourcePath;
            await deleteCommand.ExecuteNonQueryAsync(cancellationToken);
        }

        var insertSql = $"""
            INSERT INTO dbo.RagChunks
                (ChunkId, SourcePath, ChunkIndex, ChunkText, Embedding)
            VALUES
                (@ChunkId, @SourcePath, @ChunkIndex, @ChunkText,
                 CAST(@EmbeddingJson AS VECTOR({_vectorDimensions})));
            """;

        for (var index = 0; index < chunks.Count; index++)
        {
            await using var insertCommand = new SqlCommand(
                insertSql,
                connection,
                transaction);
            insertCommand.Parameters.Add(
                "@ChunkId",
                SqlDbType.UniqueIdentifier).Value = Guid.NewGuid();
            insertCommand.Parameters.Add(
                "@SourcePath",
                SqlDbType.NVarChar,
                2048).Value = sourcePath;
            insertCommand.Parameters.Add(
                "@ChunkIndex",
                SqlDbType.Int).Value = index;
            insertCommand.Parameters.Add(
                "@ChunkText",
                SqlDbType.NVarChar,
                -1).Value = chunks[index];
            insertCommand.Parameters.Add(
                "@EmbeddingJson",
                SqlDbType.NVarChar,
                -1).Value = JsonSerializer.Serialize(embeddings[index]);

            await insertCommand.ExecuteNonQueryAsync(cancellationToken);
        }

        await transaction.CommitAsync(cancellationToken);
    }

    /// <summary>
    /// Returns the nearest chunks using an exact distance calculation.
    /// </summary>
    public async Task<IReadOnlyList<RetrievedChunk>> FindNearestAsync(
        float[] queryEmbedding,
        int topK,
        CancellationToken cancellationToken = default)
    {
        if (queryEmbedding.Length != _vectorDimensions)
        {
            throw new ArgumentException(
                $"The query embedding has {queryEmbedding.Length} dimensions; "
                + $"the database expects {_vectorDimensions}.");
        }

        var searchSql = $"""
            SELECT TOP (@TopK)
                SourcePath,
                ChunkIndex,
                ChunkText,
                VECTOR_DISTANCE(
                    'cosine',
                    Embedding,
                    CAST(@QueryEmbeddingJson AS VECTOR({_vectorDimensions}))) AS Distance
            FROM dbo.RagChunks
            ORDER BY Distance ASC;
            """;

        await using var connection = new SqlConnection(_connectionString);
        await connection.OpenAsync(cancellationToken);
        await using var command = new SqlCommand(searchSql, connection);
        command.Parameters.Add("@TopK", SqlDbType.Int).Value = topK;
        command.Parameters.Add(
            "@QueryEmbeddingJson",
            SqlDbType.NVarChar,
            -1).Value = JsonSerializer.Serialize(queryEmbedding);

        var results = new List<RetrievedChunk>();
        await using var reader = await command.ExecuteReaderAsync(cancellationToken);
        while (await reader.ReadAsync(cancellationToken))
        {
            results.Add(new RetrievedChunk(
                reader.GetString(0),
                reader.GetInt32(1),
                reader.GetString(2),
                Convert.ToDouble(reader.GetValue(3))));
        }

        return results;
    }

    private async Task EnsureDatabaseExistsAsync(
        CancellationToken cancellationToken)
    {
        var masterBuilder = new SqlConnectionStringBuilder(_connectionString)
        {
            InitialCatalog = "master"
        };
        var quotedDatabaseName = "[" + _databaseName.Replace("]", "]]") + "]";
        var databaseNameLiteral = _databaseName.Replace("'", "''");
        var createDatabaseSql = $"""
            IF DB_ID(N'{databaseNameLiteral}') IS NULL
            BEGIN
                CREATE DATABASE {quotedDatabaseName};
            END;
            """;

        await using var connection = new SqlConnection(masterBuilder.ConnectionString);
        await connection.OpenAsync(cancellationToken);
        await using var command = new SqlCommand(createDatabaseSql, connection);
        await command.ExecuteNonQueryAsync(cancellationToken);
    }

    private async Task VerifyStoredSettingAsync(
        SqlConnection connection,
        string settingName,
        string expectedValue,
        CancellationToken cancellationToken)
    {
        await using var readCommand = new SqlCommand(
            """
            SELECT SettingValue
            FROM dbo.RagConfiguration
            WHERE SettingName = @SettingName;
            """,
            connection);
        readCommand.Parameters.Add(
            "@SettingName",
            SqlDbType.NVarChar,
            100).Value = settingName;

        var existingValue =
            (string?)await readCommand.ExecuteScalarAsync(cancellationToken);
        if (existingValue is not null)
        {
            if (!string.Equals(existingValue, expectedValue, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"The database was created with {settingName}='{existingValue}', "
                    + $"but the current configuration uses '{expectedValue}'. "
                    + "Use a fresh database and re-ingest files when changing embedding models or dimensions.");
            }

            return;
        }

        await using var insertCommand = new SqlCommand(
            """
            INSERT INTO dbo.RagConfiguration (SettingName, SettingValue)
            VALUES (@SettingName, @SettingValue);
            """,
            connection);
        insertCommand.Parameters.Add(
            "@SettingName",
            SqlDbType.NVarChar,
            100).Value = settingName;
        insertCommand.Parameters.Add(
            "@SettingValue",
            SqlDbType.NVarChar,
            4000).Value = expectedValue;
        await insertCommand.ExecuteNonQueryAsync(cancellationToken);
    }
}

public sealed record RetrievedChunk(
    string SourcePath,
    int ChunkIndex,
    string Text,
    double Distance);
