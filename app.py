from flask import Flask, render_template, request, Response
import json
from rag_query import answer_query

app = Flask(__name__)

@app.route("/")
def home():
    """Renders the main chat page."""
    return render_template("chat.html")

@app.route("/stream")
def stream():
    """
    This is the new endpoint for streaming responses.
    It uses Server-Sent Events (SSE) to push data to the client.
    """
    query = request.args.get("query", "") # Get query from URL parameters
    if not query:
        return Response("Error: No query provided.", status=400)

    def generate():
        """
        A generator function that yields response chunks in SSE format.
        """
        try:
            # answer_query is already a generator, so we can loop through its chunks
            for chunk in answer_query(query):
                # Format each chunk as a Server-Sent Event
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        except Exception as e:
            # Handle any errors that occur during streaming
            error_message = f"An error occurred: {str(e)}"
            yield f"data: {json.dumps({'error': error_message})}\n\n"
    
    # Return a streaming response
    return Response(generate(), mimetype='text/event-stream')

if __name__ == "__main__":
    app.run(debug=True, port=5000)
