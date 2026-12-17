from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter




def read_text_files(directory: Path)->list:
    """Reads all text files in the specified directory and returns a list of dictionaries containing file names and their content.
    Args:
        directory (Path): The directory containing text files.
    Returns:
        list: A list of dictionaries containing file names and their content."""
    
    text_files = []
    for file_path in directory.glob("*.txt"):
        print(f"Reading: {file_path.name}")
        content = file_path.read_text(encoding="utf-8")
        text_files.append({"id": file_path.name, "text": content})
    return text_files


def chunk_texts(sampleDirectory: str, chunk_size: int = 1200, chunk_overlap: int = 200):
    """Splits text files in the specified directory into chunks of specified size and overlap.
    Args:
        sampleDirectory (str): The directory containing text files.
        chunk_size (int): The target chunk size (characters).
        chunk_overlap (int): The overlap between adjacent chunks (characters).
    Returns:
        list: A list of chunked text.
    """
   
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, # target chunk size (characters)
        chunk_overlap=chunk_overlap, # overlap between adjacent chunks (characters)
    )
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / sampleDirectory
   
    docs = []
    docs = read_text_files(data_dir)

    allChunks = []
    for doc in docs:
        print(f"Document ID: {doc['id']}, Length: {len(doc['text'])} characters")
        chunks = splitter.split_text(doc['text'])
        for i, chunk in enumerate(chunks):
            print(f"  Chunk {i + 1}: Length: {len(chunk)} characters")
            allChunks.append(chunk)
    return allChunks

chunks = chunk_texts("sample_Data", chunk_size=1200, chunk_overlap=200)
print(f"Total chunks created: {len(chunks)}")