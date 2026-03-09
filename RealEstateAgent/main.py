import streamlit as st
import os
from ragapp import process_documents, generate_answer

st.title("Real Estate Research Tool")

# URL inputs
url1 = st.sidebar.text_input("URL 1")
url2 = st.sidebar.text_input("URL 2")
url3 = st.sidebar.text_input("URL 3")

# PDF uploader
uploaded_pdfs = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

placeholder = st.empty()

process_button = st.sidebar.button("Process Documents")

# session state
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

# Process URLs + PDFs
if process_button:
    try:
        urls = [url for url in (url1, url2, url3) if url != ""]

        # Save uploaded PDFs to temp folder
        pdf_paths = []
        if uploaded_pdfs:
            os.makedirs("temp_pdfs", exist_ok=True)
            for pdf in uploaded_pdfs:
                path = os.path.join("temp_pdfs", pdf.name)
                with open(path, "wb") as f:
                    f.write(pdf.read())
                pdf_paths.append(path)

        if len(urls) == 0 and len(pdf_paths) == 0:
            placeholder.text("Please provide URLs or upload PDFs")
        else:
            for status in process_documents(urls=urls, pdf_paths=pdf_paths):
                placeholder.text(status)

            st.session_state.docs_processed = True
            st.success("Documents processed successfully")

    except Exception as e:
        st.error(f"Error while processing documents: {e}")


# Question input
query = st.text_input("Question")

if query:
    try:
        if not st.session_state.docs_processed:
            raise RuntimeError("Documents not processed")

        answer, sources = generate_answer(query)

        st.header("Answer:")
        st.write(answer)

        if sources:
            st.subheader("Sources:")
            for source in sources:
                st.write(source)

    except RuntimeError:
        placeholder.text("You must process URLs or PDFs first")

    except Exception as e:
        st.error(f"Error while generating answer: {e}")