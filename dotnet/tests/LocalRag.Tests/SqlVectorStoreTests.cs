using Microsoft.Data.SqlClient;

namespace LocalRag.Tests;

public sealed class SqlVectorStoreTests
{
    [Fact]
    public async Task ReplaceDocumentChunksAsync_StoresAndSearchesVectors()
    {
        var databaseName = $"LocalRagTest_{Guid.NewGuid():N}";
        var connectionString =
            $"Server=(localdb)\\MSSQLLocalDB;Database={databaseName};"
            + "Integrated Security=true;Encrypt=true;TrustServerCertificate=true";
        var options = new RagOptions
        {
            ConnectionString = connectionString,
            EmbeddingModel = "test-embedding-model",
            VectorDimensions = 2
        };
        var store = new SqlVectorStore(options);
        var sourcePath = Path.Combine(
            Path.GetTempPath(),
            $"{Guid.NewGuid():N}.txt");

        try
        {
            await store.InitializeAsync();
            await store.ReplaceDocumentChunksAsync(
                sourcePath,
                ["nearest chunk", "distant chunk"],
                [
                    [1.0f, 0.0f],
                    [0.0f, 1.0f]
                ]);

            var nearest = await store.FindNearestAsync([1.0f, 0.0f], topK: 1);

            Assert.Single(nearest);
            Assert.Equal("nearest chunk", nearest[0].Text);
            Assert.Equal(0.0, nearest[0].Distance, precision: 6);

            // Re-ingesting a file replaces its old chunks instead of
            // accumulating stale copies.
            await store.ReplaceDocumentChunksAsync(
                sourcePath,
                ["updated chunk"],
                [[1.0f, 0.0f]]);

            var updated = await store.FindNearestAsync([1.0f, 0.0f], topK: 5);

            Assert.Single(updated);
            Assert.Equal("updated chunk", updated[0].Text);

            await store.ReplaceDocumentChunksAsync(sourcePath, [], []);

            var afterEmptyReplacement =
                await store.FindNearestAsync([1.0f, 0.0f], topK: 5);

            Assert.Empty(afterEmptyReplacement);
        }
        finally
        {
            await DropTestDatabaseAsync(connectionString, databaseName);
        }
    }

    private static async Task DropTestDatabaseAsync(
        string connectionString,
        string databaseName)
    {
        var masterConnectionString =
            new SqlConnectionStringBuilder(connectionString)
            {
                InitialCatalog = "master"
            };
        var quotedDatabaseName = "[" + databaseName.Replace("]", "]]") + "]";
        var databaseNameLiteral = databaseName.Replace("'", "''");

        await using var connection =
            new SqlConnection(masterConnectionString.ConnectionString);
        await connection.OpenAsync();
        await using var command = new SqlCommand(
            $"""
            IF DB_ID(N'{databaseNameLiteral}') IS NOT NULL
            BEGIN
                ALTER DATABASE {quotedDatabaseName}
                    SET SINGLE_USER WITH ROLLBACK IMMEDIATE;
                DROP DATABASE {quotedDatabaseName};
            END;
            """,
            connection);
        await command.ExecuteNonQueryAsync();
    }
}
