namespace LocalRag;

/// <summary>
/// Splits plain text into overlapping pieces that fit the embedding model's input.
/// </summary>
public static class TextChunker
{
    private static readonly char[] WordSeparators = [' ', '\t', '\r', '\n'];

    /// <summary>
    /// Makes chunks no longer than <paramref name="chunkSizeCharacters"/>.
    /// Adjacent chunks overlap so a sentence near a boundary is not lost.
    /// </summary>
    public static IReadOnlyList<string> Split(
        string text,
        int chunkSizeCharacters,
        int overlapCharacters)
    {
        ArgumentNullException.ThrowIfNull(text);

        if (chunkSizeCharacters <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(chunkSizeCharacters),
                "Chunk size must be greater than zero.");
        }

        var maximumOverlapExclusive =
            chunkSizeCharacters / 2 + chunkSizeCharacters % 2;
        if (overlapCharacters < 0
            || overlapCharacters >= maximumOverlapExclusive)
        {
            throw new ArgumentOutOfRangeException(
                nameof(overlapCharacters),
                "Overlap must be non-negative and less than half the chunk size.");
        }

        var chunks = new List<string>();
        var trimmedText = text.Trim();
        var start = 0;

        while (start < trimmedText.Length)
        {
            var proposedEnd = Math.Min(start + chunkSizeCharacters, trimmedText.Length);
            var end = proposedEnd;

            // Prefer a nearby word boundary, but do not make a chunk tiny just
            // because the text contains an early space.
            if (proposedEnd < trimmedText.Length)
            {
                var separator = trimmedText.LastIndexOfAny(
                    WordSeparators,
                    proposedEnd - 1,
                    proposedEnd - start);
                var minimumUsefulLength = start + chunkSizeCharacters / 2;
                if (separator >= minimumUsefulLength)
                {
                    end = separator;
                }
            }

            var chunk = trimmedText[start..end].Trim();
            if (chunk.Length > 0)
            {
                chunks.Add(chunk);
            }

            if (end == trimmedText.Length)
            {
                break;
            }

            var nextStart = Math.Max(start + 1, end - overlapCharacters);
            while (nextStart < end && char.IsWhiteSpace(trimmedText[nextStart]))
            {
                nextStart++;
            }

            start = nextStart;
        }

        return chunks;
    }
}
