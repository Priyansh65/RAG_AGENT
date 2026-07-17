from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
embedding=HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


class chunker:
    def __init__(self,documents):
        self.documents=documents
    
    def recursive_overlap(self):
        splitter=RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks=splitter.split_documents(self.documents)
        print("recursive chunks created")
        return chunks
    
    def semantic_chunk(self):
        splitter=SemanticChunker(
            embeddings=embedding,
            breakpoint_threshold_type="percentile"
        )
        chunks=splitter.split_documents(self.documents)
        print("semantic chunks created")
        return chunks
    
    def para_chunk(self):
        splitter=CharacterTextSplitter(separator="\n\n",chunk_size=4000)
        chunks=splitter.split_documents(self.documents)
        # paragraph=self.documents.page_content.split("\n\n")
        # chunks=[p.strip() for p in paragraph if p.strip()]
        print("para chunks created")
        return chunks
    
    def fixed_chunk(self):
        splitter= CharacterTextSplitter(chunk_size=1000)
        chunks= splitter.split_documents(self.documents)

        print("fixed chunks created")
        return chunks

    