from PyPDF2 import PdfReader

def read_pdf_text(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        txt = page.extract_text() or ""
        text += txt + " "
    return text
