from src.file_loader import MainLoader
from src.chunking import chunker
from src.vectorizer import vectorize

ml=MainLoader()
doc= ml.document_loader()

ch= chunker(doc)

ro= ch.recursive_overlap()
ch.semantic_chunk()
ch.para_chunk()
ch.fixed_chunk()

v= vectorize(ro)
v.dense_vector()
v.sparse_vector()
v.graph_vectorstore()

