from flask import Flask, render_template, request, jsonify
from src.vectorizer import vectorize
from src.retrieval import mainretriever
from generation.ollama_gen import generate_response
from src.file_loader import MainLoader
from src.chunking import chunker
from generation.gemini_gen import geminiresponse

ml=MainLoader()
doc= ml.document_loader()

ch= chunker(doc)
ro= ch.recursive_overlap()

vt=vectorize(ro)
vector_db= vt.dense_vector()

rt= mainretriever()
app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    query = request.form.get("query", "")
    print(query)

    # ---------------------------------------------------------
    # No response logic here. Put your answer manually below.
    context= rt.Topkretriever(query, vector_db, 5)
    sys_prompt = f'''
    You are a senior advisor of a Real Estate Company. \
    Answer only based on the context provided. \
    If the answer is not in the context, say 'I don't know, please contact someone else'.
    \n\nContext:\n{context}\n\nQuestion: {query}
    '''

    response = geminiresponse(sys_prompt)

    return jsonify({"query": query, "response": response})


if __name__ == "__main__":
    app.run(debug=True)


