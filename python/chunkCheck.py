from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter




def read_text_files(directory):
    text_files = []
    for file_path in directory.glob("*.txt"):
        print(f"Reading: {file_path.name}")
        content = file_path.read_text(encoding="utf-8")
        text_files.append({"id": file_path.name, "text": content})
    return text_files




base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "sample_data"
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,  # target chunk size (characters)
    chunk_overlap=200,  # overlap between adjacent chunks (characters)
)

docs = read_text_files(data_dir)
for doc in docs:
    print(f"Document ID: {doc['id']}, Length: {len(doc['text'])} characters")
    chunks = splitter.split_text(doc['text'])
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i + 1}: Length: {len(chunk)} characters")