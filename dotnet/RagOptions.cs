using System.Text.Json;

namespace LocalRag;

/// <summary>
/// Settings that control the local RAG pipeline.
/// </summary>
public sealed class RagOptions
{
    public string ConnectionString { get; set; } = "";
    public string OllamaBaseUrl { get; set; } = "";
    public string ChatModel { get; set; } = "";
    public string EmbeddingModel { get; set; } = "";
    public int VectorDimensions { get; set; }
    public int ChunkSizeCharacters { get; set; }
    public int ChunkOverlapCharacters { get; set; }
    public int EmbeddingBatchSize { get; set; }
    public int TopK { get; set; }

    public static async Task<RagOptions> LoadAsync()
    {
        // appsettings.json is copied beside the compiled application so it is
        // available whether the app is started with dotnet run or directly.
        var settingsPath = Path.Combine(AppContext.BaseDirectory, "appsettings.json");
        if (!File.Exists(settingsPath))
        {
            throw new FileNotFoundException(
                $"Could not find configuration file: {settingsPath}");
        }

        var json = await File.ReadAllTextAsync(settingsPath);
        var options = JsonSerializer.Deserialize<RagOptions>(
            json,
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true });

        if (options is null)
        {
            throw new InvalidOperationException(
                $"Configuration file could not be read: {settingsPath}");
        }

        // Environment variables allow changing local settings without editing
        // the checked-in defaults.
        options.ConnectionString = Environment.GetEnvironmentVariable("LOCALRAG_CONNECTION_STRING") ?? options.ConnectionString;
        options.OllamaBaseUrl = Environment.GetEnvironmentVariable("LOCALRAG_OLLAMA_URL") ?? options.OllamaBaseUrl;
        options.ChatModel = Environment.GetEnvironmentVariable("LOCALRAG_CHAT_MODEL") ?? options.ChatModel;
        options.EmbeddingModel = Environment.GetEnvironmentVariable("LOCALRAG_EMBEDDING_MODEL") ?? options.EmbeddingModel;

        options.VectorDimensions = ReadIntSetting( "LOCALRAG_VECTOR_DIMENSIONS", options.VectorDimensions);
        options.ChunkSizeCharacters = ReadIntSetting( "LOCALRAG_CHUNK_SIZE", options.ChunkSizeCharacters);
        options.ChunkOverlapCharacters = ReadIntSetting( "LOCALRAG_CHUNK_OVERLAP", options.ChunkOverlapCharacters);
        options.EmbeddingBatchSize = ReadIntSetting( "LOCALRAG_EMBEDDING_BATCH_SIZE", options.EmbeddingBatchSize);
        options.TopK = ReadIntSetting("LOCALRAG_TOP_K", options.TopK);

        options.Validate();
        return options;
    }

    private static int ReadIntSetting(string name, int currentValue)
    {
        var value = Environment.GetEnvironmentVariable(name);
        if (value is null)
        {
            return currentValue;
        }

        if (!int.TryParse(value, out var parsed))
        {
            throw new ArgumentException(
                $"Environment variable {name} must be a whole number.");
        }

        return parsed;
    }

    private void Validate()
    {
        if (string.IsNullOrWhiteSpace(ConnectionString))
        {
            throw new ArgumentException("The SQL Server connection string is empty.");
        }

        if (!Uri.TryCreate(OllamaBaseUrl, UriKind.Absolute, out var ollamaUri)
            || (ollamaUri.Scheme != Uri.UriSchemeHttp
                && ollamaUri.Scheme != Uri.UriSchemeHttps))
        {
            throw new ArgumentException(
                "OllamaBaseUrl must be an absolute HTTP or HTTPS URL.");
        }

        if (string.IsNullOrWhiteSpace(ChatModel))
        {
            throw new ArgumentException("ChatModel must not be empty.");
        }

        if (string.IsNullOrWhiteSpace(EmbeddingModel))
        {
            throw new ArgumentException("EmbeddingModel must not be empty.");
        }

        // SQL Server's VECTOR type supports up to 1,998 dimensions.
        if (VectorDimensions is < 1 or > 1998)
        {
            throw new ArgumentOutOfRangeException(
                nameof(VectorDimensions),
                "VectorDimensions must be between 1 and 1,998.");
        }

        if (ChunkSizeCharacters <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(ChunkSizeCharacters),
                "ChunkSizeCharacters must be greater than zero.");
        }

        var maximumOverlapExclusive =
            ChunkSizeCharacters / 2 + ChunkSizeCharacters % 2;
        if (ChunkOverlapCharacters < 0
            || ChunkOverlapCharacters >= maximumOverlapExclusive)
        {
            throw new ArgumentOutOfRangeException(
                nameof(ChunkOverlapCharacters),
                "ChunkOverlapCharacters must be non-negative and less than half the chunk size.");
        }

        if (EmbeddingBatchSize <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(EmbeddingBatchSize),
                "EmbeddingBatchSize must be greater than zero.");
        }

        if (TopK <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(TopK),
                "TopK must be greater than zero.");
        }

        var connection = new Microsoft.Data.SqlClient.SqlConnectionStringBuilder(
            ConnectionString);
        if (string.IsNullOrWhiteSpace(connection.InitialCatalog))
        {
            throw new ArgumentException(
                "The SQL Server connection string must include a database name.");
        }
    }
}
