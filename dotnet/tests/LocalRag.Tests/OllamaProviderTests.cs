using System.Net;
using System.Text;

namespace LocalRag.Tests;

public sealed class OllamaProviderTests
{
    [Fact]
    public async Task EmbedAsync_UsesEmbeddingResponseFromOllama()
    {
        using var httpClient = CreateClient(
            """{"embeddings":[[0.25,0.75],[0.5,0.5]]}""");
        var provider = new OllamaEmbeddingProvider(httpClient, "test-embedder");

        var embeddings = await provider.EmbedAsync(["first", "second"]);

        Assert.Equal(2, embeddings.Count);
        Assert.Equal([0.25f, 0.75f], embeddings[0]);
        Assert.Equal([0.5f, 0.5f], embeddings[1]);
    }

    [Fact]
    public async Task CompleteAsync_ReturnsTheChatMessageContent()
    {
        using var httpClient = CreateClient(
            """{"message":{"role":"assistant","content":"Answer from the source."}}""",
            expectedPath: "/api/chat");
        var provider = new OllamaChatProvider(httpClient, "test-chat");

        var answer = await provider.CompleteAsync("system", "question");

        Assert.Equal("Answer from the source.", answer);
    }

    [Fact]
    public async Task EmbedAsync_ReportsAnOllamaErrorResponse()
    {
        using var httpClient = CreateClient(
            """{"error":"model not found"}""",
            HttpStatusCode.NotFound);
        var provider = new OllamaEmbeddingProvider(httpClient, "missing-model");

        var exception = await Assert.ThrowsAsync<HttpRequestException>(
            () => provider.EmbedAsync(["text"]));

        Assert.Contains("model not found", exception.Message);
    }

    private static HttpClient CreateClient(
        string responseJson,
        HttpStatusCode statusCode = HttpStatusCode.OK,
        string expectedPath = "/api/embed")
    {
        var handler = new StubHttpMessageHandler(
            responseJson,
            statusCode,
            expectedPath);
        return new HttpClient(handler)
        {
            BaseAddress = new Uri("http://localhost:11434/")
        };
    }

    private sealed class StubHttpMessageHandler(
        string responseJson,
        HttpStatusCode statusCode,
        string expectedPath) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            Assert.NotNull(request.RequestUri);
            Assert.Equal(expectedPath, request.RequestUri!.AbsolutePath);

            var response = new HttpResponseMessage(statusCode)
            {
                Content = new StringContent(
                    responseJson,
                    Encoding.UTF8,
                    "application/json")
            };
            return Task.FromResult(response);
        }
    }
}
