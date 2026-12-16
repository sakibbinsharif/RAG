namespace LocalRag.Tests;

public sealed class TextChunkerTests
{
    [Fact]
    public void Split_TrimsShortTextAndReturnsOneChunk()
    {
        var chunks = TextChunker.Split("  A short document.  ", 100, 10);

        Assert.Equal(["A short document."], chunks);
    }

    [Fact]
    public void Split_ReturnsNoChunksForWhitespace()
    {
        var chunks = TextChunker.Split(" \r\n\t ", 100, 10);

        Assert.Empty(chunks);
    }

    [Fact]
    public void Split_OverlapsAdjacentChunksWithoutExceedingLimit()
    {
        var text = new string('x', 250);
        var chunks = TextChunker.Split(text, 100, 20);

        Assert.Equal(3, chunks.Count);
        Assert.All(chunks, chunk => Assert.InRange(chunk.Length, 1, 100));
        Assert.Equal(chunks[0][80..], chunks[1][..20]);
        Assert.Equal(chunks[1][80..], chunks[2][..20]);
    }

    [Fact]
    public void Split_RejectsOverlapThatCanPreventProgress()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            () => TextChunker.Split("some text", 100, 50));
    }
}
