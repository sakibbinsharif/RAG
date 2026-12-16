using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LocalRag;

/// <summary>
/// Creates vectors from text. A future OpenAI implementation can use the same
/// interface without changing ingestion or question-answering code.
/// </summary>
public interface IEmbeddingProvider
{
    Task<IReadOnlyList<float[]>> EmbedAsync(
        IReadOnlyList<string> texts,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Produces a grounded chat response. The RAG flow does not depend on Ollama's
/// specific HTTP request format.
/// </summary>
public interface IChatProvider
{
    Task<string> CompleteAsync(
        string systemPrompt,
        string userPrompt,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Calls Ollama's local embedding endpoint.
/// </summary>
public sealed class OllamaEmbeddingProvider : IEmbeddingProvider
{
    private static readonly JsonSerializerOptions JsonOptions =
        new(JsonSerializerDefaults.Web);

    private readonly HttpClient _httpClient;
    private readonly string _model;

    public OllamaEmbeddingProvider(HttpClient httpClient, string model)
    {
        _httpClient = httpClient;
        _model = model;
    }

    public async Task<IReadOnlyList<float[]>> EmbedAsync(
        IReadOnlyList<string> texts,
        CancellationToken cancellationToken = default)
    {
        if (texts.Count == 0)
        {
            return [];
        }

        using var response = await _httpClient.PostAsJsonAsync(
            "api/embed",
            new EmbedRequest(_model, texts),
            JsonOptions,
            cancellationToken);

        var body = await response.Content.ReadAsStringAsync(cancellationToken);
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException(
                $"Ollama embedding request failed with HTTP {(int)response.StatusCode}: "
                + OllamaHttpResponse.Summarize(body));
        }

        var result = JsonSerializer.Deserialize<EmbedResponse>(body, JsonOptions);
        if (result?.Embeddings is null)
        {
            throw new InvalidOperationException(
                "Ollama returned a response without an embeddings array.");
        }

        if (result.Embeddings.Count != texts.Count)
        {
            throw new InvalidOperationException(
                $"Ollama returned {result.Embeddings.Count} embeddings for {texts.Count} texts.");
        }

        return result.Embeddings
            .Select((embedding, index) =>
            {
                if (embedding.Length == 0)
                {
                    throw new InvalidOperationException(
                        $"Ollama returned an empty embedding for item {index}.");
                }

                return embedding;
            })
            .ToArray();
    }

    // The request and response types are private because they are specific to Ollama's API. https://ollama.com/library/embeddinggemma
    private sealed record EmbedRequest(
        [property: JsonPropertyName("model")] string Model,
        [property: JsonPropertyName("input")] IReadOnlyList<string> Input);

    private sealed class EmbedResponse
    {
        [JsonPropertyName("embeddings")]
        public List<float[]>? Embeddings { get; init; }
    }
}

/// <summary>
/// Calls Ollama's local chat endpoint with streaming disabled so the full answer
/// can be displayed as one response.
/// </summary>
public sealed class OllamaChatProvider : IChatProvider
{
    private static readonly JsonSerializerOptions JsonOptions =
        new(JsonSerializerDefaults.Web);

    private readonly HttpClient _httpClient;
    private readonly string _model;

    public OllamaChatProvider(HttpClient httpClient, string model)
    {
        _httpClient = httpClient;
        _model = model;
    }

    public async Task<string> CompleteAsync(
        string systemPrompt,
        string userPrompt,
        CancellationToken cancellationToken = default)
    {
        var request = new ChatRequest(
            _model,
            [
                new ChatMessage("system", systemPrompt),
                new ChatMessage("user", userPrompt)
            ],
            Stream: false);

        using var response = await _httpClient.PostAsJsonAsync(
            "api/chat",
            request,
            JsonOptions,
            cancellationToken);

        var body = await response.Content.ReadAsStringAsync(cancellationToken);
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException(
                $"Ollama chat request failed with HTTP {(int)response.StatusCode}: "
                + OllamaHttpResponse.Summarize(body));
        }

        var result = JsonSerializer.Deserialize<ChatResponse>(body, JsonOptions);
        var answer = result?.Message?.Content;
        if (string.IsNullOrWhiteSpace(answer))
        {
            throw new InvalidOperationException(
                "Ollama returned a chat response without answer text.");
        }

        return answer.Trim();
    }

    private sealed record ChatRequest(
        [property: JsonPropertyName("model")] string Model,
        [property: JsonPropertyName("messages")] IReadOnlyList<ChatMessage> Messages,
        [property: JsonPropertyName("stream")] bool Stream);

    private sealed record ChatMessage(
        [property: JsonPropertyName("role")] string Role,
        [property: JsonPropertyName("content")] string Content);

    private sealed class ChatResponse
    {
        [JsonPropertyName("message")]
        public ChatMessage? Message { get; init; }
    }
}

internal static class OllamaHttpResponse
{
    public static string Summarize(string responseBody)
    {
        const int maximumCharacters = 500;
        var compactBody = responseBody.ReplaceLineEndings(" ").Trim();
        return compactBody.Length <= maximumCharacters
            ? compactBody
            : compactBody[..maximumCharacters] + "...";
    }
}
