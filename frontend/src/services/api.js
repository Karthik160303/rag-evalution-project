
import axios from "axios";

const API = axios.create({
  baseURL: "http://localhost:8000",
  headers: {
    "Content-Type": "application/json",
  },
});

export const sendQuestion = async (query, topK = 5) => {
  try {
    const response = await API.post("/chat", {
      query,
      top_k: topK,
    });

    return response.data;
  } catch (error) {
    console.error("API request failed:", error);

    if (error.response) {
      throw new Error(
        error.response.data.detail || "Backend request failed."
      );
    }

    throw new Error(
      "Cannot connect to the backend. Check whether FastAPI is running."
    );
  }
};
