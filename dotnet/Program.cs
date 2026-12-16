using System.Net.Http;
using System.Text.Json;
using LocalRag;
using Microsoft.Data.SqlClient;

namespace LocalRag;

/// <summary>
/// Starts the small command-line application and connects its parts together.
/// </summary>
internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "help" or "--help" or "-h")
        {
            PrintUsage();
            return 0;
        }

        try
        {
            var options = await RagOptions.LoadAsync();
            using var httpClient = new HttpClient
            {
                BaseAddress = new Uri(options.OllamaBaseUrl.TrimEnd('/') + "/"),
                Timeout = TimeSpan.FromMinutes(5)
            };

            // The interfaces keep the RAG workflow independent from Ollama.
            IEmbeddingProvider embeddingProvider =
                new OllamaEmbeddingProvider(httpClient, options.EmbeddingModel);
            IChatProvider chatProvider =
                new OllamaChatProvider(httpClient, options.ChatModel);
            var vectorStore = new SqlVectorStore(options);
            var application = new RagApplication(
                options,
                embeddingProvider,
                chatProvider,
                vectorStore);

            switch (args[0].ToLowerInvariant())
            {
                case "init" when args.Length == 1:
                    await application.InitializeAsync();
                    Console.WriteLine("LocalRag database is ready.");
                    return 0;

                case "ingest" when args.Length == 2:
                    await application.IngestAsync(args[1]);
                    return 0;

                case "ask" when args.Length >= 2:
                    await application.AskAsync(string.Join(' ', args.Skip(1)));
                    return 0;

                default:
                    PrintUsage();
                    return 1;
            }
        }
        catch (Exception exception) when (
            exception is HttpRequestException
            or SqlException
            or IOException
            or InvalidOperationException
            or JsonException
            or ArgumentException
            or TaskCanceledException)
        {
            // These are expected startup or user-input failures. Print the
            // actual error, but avoid hiding it behind a generic success result.
            Console.Error.WriteLine($"Error: {exception.Message}");
            return 1;
        }
    }

    private static void PrintUsage()
    {
        Console.WriteLine(
            """
            LocalRag - a local text-file RAG prototype

            Commands:
              dotnet run -- init
                  Create the local database and tables.
              dotnet run -- ingest <folder>
                  Index .txt and .md files in the folder and its subfolders.
              dotnet run -- ask <question>
                  Retrieve matching chunks and ask the local chat model.
              dotnet run -- help
                  Show this help.
            """);
    }
}
