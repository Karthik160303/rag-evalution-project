
import axios from "axios";

const API = axios.create({
  baseURL: "http://localhost:8000",
  headers: {
    "Content-Type": "application/json",
  },
});

// Separate instance for PDF uploads.
// The browser/Axios will set the multipart boundary automatically.
const UPLOAD_API = axios.create({
  baseURL: "http://localhost:8000",
});

// 1. Send a question to the RAG backend
export const sendQuestion = async (
  query,
  topK = 5,
  documentId = null
) => {
  try {
    const response = await API.post("/chat", {
      query,
      top_k: topK,
      document_id: documentId,
    });

    return response.data;
  } catch (error) {
    console.error("Chat API failed:", error);

    throw new Error(
      error.response?.data?.detail ||
      "Cannot connect to the backend."
    );
  }
};

// 2. Get the list of uploaded documents
export const getDocuments = async () => {
  try {
    const response = await API.get("/documents");
    return response.data;
  } catch (error) {
    console.error("Document listing failed:", error);

    throw new Error(
      error.response?.data?.detail ||
      "Unable to retrieve documents."
    );
  }
};

// 3. Upload a PDF document
export const uploadDocument = async (
  file,
  confirmSameName = false
) => {
  try {
    const formData = new FormData();

    formData.append("file", file);
    formData.append(
      "confirm_same_name",
      String(confirmSameName)
    );

    const response = await UPLOAD_API.post(
      "/documents/upload",
      formData
    );

    return response.data;
  } catch (error) {
    console.error("Document upload failed:", error);

    throw new Error(
      error.response?.data?.detail ||
      "Unable to upload the document."
    );
  }
};
