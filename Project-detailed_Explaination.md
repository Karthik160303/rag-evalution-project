"DocuSense: Local RAG Q\&A System



IT is a Retrieval Augmented Generation(RAG) system with an automated evaluation framework.



objectives:

Accept PDF documents

Extract txt from docs

Divide into smaller chunks

Convert chunks into numerical vectors called embeddings

store the embeddings in a vector database

Retrieve relevant information based on a user's question

generate answers using an LLM

Evaluate the quality of retrieval and generated answers

Display evaluation results through an interactive dashboard.





Aim of this project:

Suppose you have a specific PDF containing information about Your company rules and conditions. You want the LLM to answer based on that PDF.



Here, RAG becomes useful,yours system retrives relevant information from the PDF and supplies that information to the LLM before generating an answer.



&#x09;	-:RAG system architecture:-

&#x09;			

&#x09;		Phase 1:  PDF Document

&#x09;			  Docker Guide PDF





&#x09;		Phase 2: Document Ingestion

&#x09;			 Extraction → Cleaning → Chunking





&#x09;		Phase 3: Embeddings and Vector Storage

&#x09;			 Ollama Embeddings → Qdrant





&#x09;			User asks a question

&#x09;		Example: How do Docker containers work?





&#x09;		Phase 3: Semantic Retrieval

&#x09;			 Find relevant document chunks





&#x09;		Phase 4: RAG Generation

&#x09;			 Retrieved context + Question → Ollama LLM





&#x09;		Generated Answer





&#x09;		Phase 5: Evaluation

&#x09;			 Retrieval metrics + Answer quality metrics







&#x09;		Phase 6: Streamlit Dashboard

&#x09;			 Charts, scores and individual results





Phase 1:



&#x09;Establishment of the project structure and prepares the development environment.

&#x09;

&#x09;Technologies used for well-organized python project:

&#x09;	python 3.12

&#x09;	VS code 

&#x09;	Git and GitHub

&#x09;	Virtual environment(venv)

&#x09;	Pydantic

&#x09;	Pytest



&#x09;we have created a virtual environment named : (.venv) and activated it to keep the dependencies of the project isolated from the global python. Virtual environments prevents unnecessary dependency conflicts.





PROJECT STRUCTURE



RAG-PROJECT/

│

├── ingestion/

│   ├── models.py

│   ├── document\_loader.py

│   ├── text\_cleaner.py

│   ├── chunking.py

│   └── embedding.py

│

├── vectorstore/

│   ├── config.py

│   ├── qdrant\_store.py

│   └── indexing.py

│

├── retrieval/

│   └── retriever.py

│

├── generation/

│   ├── llm\_client.py

│   ├── prompt\_builder.py

│   └── rag\_chain.py

│

├── evaluation/

│   ├── dataset.json

│   ├── evaluator.py

│   ├── answer\_evaluator.py

│   ├── run\_retrieval\_evaluation.py

│   ├── run\_full\_evaluation.py

│   └── full\_evaluation\_results.json

│

├── dashboard/

│   └── app.py

│

├── tests/

│

├── data/

│

├── requirements.txt

└── .gitignore



Created a Pydantic data models to maintain consistent document structure.

Pydanatic is used because it provides data validation and makes it easier to pass structured objects between different modules.

Example:

&#x09;class DocumentChunk(BaseModel):

&#x09;	document\_id: str	{ identifies the original document }

&#x09;	chunk\_id : str		{ identifies an individual chuck }

&#x09;	source : str		{ Original document source/Name }

&#x09;	page\_number : int | None = None { Original PDF page number }

&#x09;	text : str		{ Extracted chunk content }

&#x09;	embedding : list\[float] | None = None { Numerical representation of text }



So Phase 1: A properly structures python project with a working development environment and resuable data models.



\*---------------------------------------------------------------------------------------------------------------------------------------------------------\*



### **Phase 2:**



&#x09;Here, we aim to convert PDF documents into clean,structured text that can be processed by the RAG system.



A pdf is not directly suitable for semantic retrieval. We need to extract and prepare its content first.



Technologies used :

&#x09;PyMUPDF

&#x09;Python

&#x09;Pydantic



To give the pdf to the system, 

created a folder names: ingestion



##### loading the document:  			**document\_loader.py**

&#x09;	\[In this checks whether PDF exists, extracts text from each page,cleans extracted text, creates structured document Page objects, skips pages with no usable text]

&#x09;	\[  implementation: load\_pdf(pdf\_path,document\_id)  ]





##### clean the extracted content: 		**text\_cleaner.py**

&#x09;	\[PDF extraction produces unnecessary whitespace, multiple newline characters, irregular spacing, formatting artifacts to clean all this unnecessaries]





##### To divide document into chunks: 	**chunking.py**



&#x09;	\[Chunking divides a large document into smaller pieces of text]

&#x09;	\[ implementation uses: chunk\_size = 1000

&#x09;			      chunk\_overlap = 200

&#x09;	  SO it means chunk 1: words 1 - 1000 and chunk 2: 801 -1800 and chunk 3: 1601 -2600 ]

&#x09;	\[ It also generates unique chunk-IDs eg: dockermanual\_001\_p002\_c001 where p=page\_number and c= chunk number]



\*---------------------------------------------------------------------------------------------------------------------------------------------------------\*



### **Phase 3:** 

&#x09;This phase converts text into numerical vectors and stores them in a vector database.

&#x09;It is core of semantic search.



Technologies used :

&#x09;Ollama

&#x09;nomic-embed-text

&#x09;Qdrant

&#x20;    python Requests

&#x20;    Cosine similarity



Here we create embeddings. Basically, An embedding is a numerical representation of text.



##### To create embeddings :         **ingestion/embedding.py**



&#x09;		   \[ Here, created a class EmbeddingSerice:

&#x09;		    it provides three important methods: 1- embed\_document()    converts one document into an embedding

&#x09;							 2- embed\_documents()   converts multiple documents into embeddings

&#x09;							 3- embed\_query()	converts a user question into an embedding



nomic-embed-text: 

&#x20;     - nomic-embed-text is a lightweight, open-source text embedding model by Nomic AI designed to convert text into numerical vectors for local semantic search and Retrieval-Augmented 	Generation (RAG) in Ollama. It has vector dimension/ vector\_size of 768.



Prefixes of nomic-embed-text:

&#x09;1: search\_document -used when indexing/storing the knowledge base,articles,PDFs or text chunks into a vector database(like Qdrant)



&#x20;	2: search\_query	   -used at run time when a user types a question or search to look up information.++++



A vector database stores and searches numerical vectors. eg:  Qdrant

Qdrant is an open-source, high-performance vector database and vector similarity search engine written in Rust,designed to store,indeex and search high-dimensional embeddings(like 768 dimensional vectors from nomic-embed-text).

&#x09;Qdrant implementation performs:

&#x09;1. Collection creation.

&#x09;2. Vector insertion.

&#x09;3. Payload storage.

&#x09;4. Similarity search.

&#x09;5. Conversion of search results into Retrieved Chunk objects.



Cosine similarity:

&#x09;it measures the similarity between two vectors based on the angle between them.

&#x09;	

{Cosine Similarity} = A . B / ||A|| ||B||

&#x09;	where A = Document embedding

&#x09;	      B = Query embedding

&#x09;	      Dot product = Numerical product of the vectors.

&#x09;	      Norm = vector magnitude.

A higher cosine similarity generally indicates that two vectors are more semantically similar.





#### H**ere, created a folder names: vectorstore**



##### to maintain the vector configuration:  			**vectorstore/config.py**

&#x09;						(this file contains the settings for your Qdrant database.)





##### to store and search the text/document embedding :	**vectorstore/qdrant\_store.py**

&#x09;						(qdrant\_store.py is the database management layer of this RAG application. This file performs the actual operations on Qdrant database.)





##### to create the indexing :  				vectorstore/indexing.py

&#x09;						(it convert document chunks into embeddings and store them in qdrant. indexing.py prepares your PDF chunks for semantic search.)







##### **vectorstore/config.py:**

this supplies configuration to the database components, while run\_phase3.py coordinates the phase3 execution.





How does it work?

Suppose Phase 2 has generated five document chunks.



The indexing process:

1\. Receives the five chunks.

2\. Sends their text to the embedding service.

3\. Receives five numerical vectors.

4\. Passes the chunks and vectors to Qdrant.

5\. Stores the records in the collection.



Indexing Process:

&#x20;1.Document chunks(output from phase 2)



&#x20;2.Indexig.py (coordinates the indexing process)



&#x20;3.Embedding.py (Generates numerical vectors)



&#x20;4.Qdrant database (Stores vectors and metadata)





##### **Retrieval/retriever.py:**

&#x20;- it finds most relevant document chunks for a user's question.

Process:

&#x09;Receives the question.

&#x09;Uses EmbeddingService to convert it into a vector.

&#x09;Sends that vector to Qdrant.

&#x09;Qdrant compares it with stored document vectors.

&#x09;Returns the most relevant chunks.



Retrieve method:

retrieve(

&#x20;   query,

&#x20;   top\_k=5,

&#x20;   document\_id=None

)

retriever.py is the search engine of this RAG application.





##### **data/qdrant/**

it stores the local Qdrant database.

It is a folder, it stores the database data, including indexed vectors and associated information.

It is important because it saves the indexed data locally, which avoids the need to regenerate all the embeddings every time.





##### **run\_phase3.py**



To run and test the complete phase 3 pipeline.

Its responsibility includes:

Initializing the embedding service

connecting to Qdrant

creating or accessing the collection 

preparing document chunks.

Generating embeddings

Indexing chunks

Running retrieved queries

Displaying retrieved results.



This script helps verify whether your embedding, storage and retrieval components work together.





Phase 3 test files:



###### **test\_embedding.py :** 

test embedding, generation and validation



###### **test\_indexing.py :** 

chunking indexing and storage



###### **test\_retriever.py :** 

query embedding and retrieval





To test all the tests across the project:

&#x20;-- *python -m pytest tests/ -v*









\*---------------------------------------------------------------------------------------------------------------------------------------------------------\*



#### **Phase 4**

\*---------------------------------------------------------------------------------------------------------------------------------------------------------\*



the purpose of phase 4 is to build the actual RAG pipeline.

RAG stands for:

\- Retrieval: Find relevant information from your documents.

\- Augmented: Add that information to the LLM's prompt.

\- Generation: Ask the LLM to generate an answer using the supplied information.



generation/llm\_client.py: connects python project to Ollama LLM and generates responses using llama3.2.3b Model.

generation/prompt\_builder.py: creates a prompt containing the user's question and retrived chunks.

generation/rag\_chain.py: connects retrieval,prompt construction and LLM generation into one pipeline.

run\_phase4.py: Runs the complete question-answering workflow





Workflow of Phase 4:



&#x09;User asks a question



&#x09;Retriever



&#x09;Prompt Builder



&#x09;Ollama LLm

&#x09;

&#x09;RAG response

&#x20;

Prompt Builder:



&#x09;Here, think of prompt builder may be as a messenger between the retriever and the LLM. It prepares instructions for the LLM



example:

Prompt sent to LLM

&#x09;Instruction:Answer the question using only the provided context. If the context does not contain the answer, say that you don't have enough information.



The prompt builder does not search the PDF and does not generate the final answer. Its job is to prepare the question, retrieved text, and instructions in a format the LLM can understand.





Rag Chain:

&#x09;IT connects all the individual components of yours RAG system into one complete workflow.

&#x09;Here, each component performs one task, and the output of one component becomes the input for the next.





##### **generation/rag\_chain.py:**



&#x09;it coordinates the retriever,prompt builder and LLM client.



&#x09;Without RAG Chain we would have to manually call the retriever, prepare the prompt,call LLM  and collect the results every time.

&#x09;The RAG chain puts these steps together behind one operation,such as:



&#x09;response = rag\_chain.ask("User's Question")





##### **run\_phase4.py:**

&#x09;It executes and test the complete RAG pipeline.

&#x09;This is the file need to be run to iteract with the RAG system.



cmd used to run this is :

&#x09;" *python -m run\_phase4* "







WHEN NO RELEVANT CHUNKS ARE FOUND....!

&#x09;The retriever comverts the question into an embedding and searchers the vector database. IT may return no relevant chunks/ chunks are not useful for anwering the question.

The rag\_chain,py checks whether the retriever returned any chunks.

The system return the statement given in the condition when the no chunks are retrieved.



example:

if not retrieved\_chunks:

&#x20;   return RAGResponse(

&#x20;       answer="I don't have enough information in the document.",

&#x20;       retrieved\_chunks=\[]

&#x20;   )



\*---------------------------------------------------------------------------------------------------------------------------------------------------------\*

#### 

#### Phase 5:

\*---------------------------------------------------------------------------------------------------------------------------------------------------------\*





The objective is to measure the performance and quality of your RAG system.



Here, two major things are evaluated:

1.Retrieval quality:  Is the system finding the correct information from the PDF?.

2.Answer quality:     Is the LLM generating a correct and relevant answer using the retrieved information?. 





###### PHASE 5 ARCHITECTURE:

&#x09;				Evaluation Dataset

&#x09;		Questions, reference answers and relevant chunk IDs



&#x09;					|



&#x20; 					  RAG Pipeline

&#x09;			Retrieves chunks and generates answers



&#x09;					|



&#x09;Retrieval Evaluation					Answer Evaluation

&#x09;Precision, Recall, MRR, Hit Rate 		Faithfulness, Answer Relevancy

&#x09;			

&#x09;					|

&#x09;					

&#x09;				Evaluation Reports

&#x09;			JSON files containing evaluation results











##### evaluation/dataset.json  :

&#x09;- stores the questions and expected information for evaluation

&#x09;- it provides a fixed dataset that let us run the same tests repeatedly and compare after making changes.







Retrieval Evaluation:

&#x09;- check whether the retriever finds the correct document chunks.



&#x09;- to measure are how good results are- in this project 4 retrieval matrics.

&#x09;	

###### 1\. Precision@K

&#x09;- it answers :- how many of the retrieved chunks are relevant?

&#x09;		if 5 chunks are retrieved, out of those only 3 are relevant.

&#x09;		Precision@k =Relevant Retrieved / Total retrieved 				

&#x09;		 (Precision@5 = 3/5 = 0.6)= 60%. this means 60% of the retrieved chunks were relevant according to the evaluation labels.



###### 2.Recall@K

&#x09;-it answers :- how many of the expected relevant chunks did the retriever finds?

&#x09;	       if the dataset identifies 4 relevant chunks, the retriever finds 3 of them.

&#x09;		Recall@K = Relevant Retrieved / Total Relevant 

&#x09;		Recall@5 =  3/4 = 0.75 This means the retriever found 75% of the expected relevant chunks.



###### 3.Mean Reciprocal Rank(MRR)

&#x09;- it answers :- how high is the first relevant chunk ranked?

&#x09; suppose the retriever returns 5 chunks where  Rank	Chunk		Relevant

&#x09;						1	chunk A		NO

&#x09;						2	chunk B		NO

&#x09;						3	chunk C		YES

&#x09;						4	chunk D		NO

&#x09;						5	chunk e		YES

&#x09;		Since the first relevant chunk is ranked in 3 (i.e: the first YES)

&#x09;		

&#x09;		 RR = 1/3 = 0.333

&#x09;		MRR calculates the average reciprocal rank across all evaluation questions.  

&#x09;		A higher MRR means relevant chunks tend to appear closer to the top.





&#x09;

###### 4.Hit Rate@K

&#x09;-it answer :- Did the retriever find at least one relevant chunk?

&#x09;suppose for Q1 :relevant chunk found.

&#x09;	    Q2 :relevant chunk found.

&#x09;	    Q3 : No relevant chunk found

&#x09;Hit Rate@K = Questions with a Hit / total questions  

&#x09;Hit Rate@K = 2/3 = 0.667

&#x09;A higher hit rate means more questions have at least one relevant result in their retrieved chunks.



















### **Folder Evaluation** 

##### evaluation/evaluator.py :



&#x09;-it calculates retrieval evaluation metrics.

&#x09;- it contains the logic for calculating: Precision@K, Recall@K, MRR(Reciprocal rank),Hit Rates@K, combined retrieval evaluation.

&#x09;- It receives the retrieved chunk ids and expected relevant chunk ids ,then calculates the metrics.





##### evaluation/inspect\_chunks.py :



&#x09;-its purpose is to manually inspect the chunks returned by the retriever.

&#x09;-it helps to understand

* &#x09;which chunks were retrieved?
* &#x20;    what text does each chunk contain?
* &#x20;    what similarity score did it receive?
* &#x20;    is the retrieved information actually relevant?  

&#x09;



##### evaluation/run\_retrieval\_evalution.py :



&#x09;-its purpose is to run retrieval evaluation across all questions in the dataset.

&#x09;instead of calculating metrics manually for every question, this file:

* &#x20;loads the evaluation dataset.
* Retrieves chunks for each question.
* compare retrieved IDs with expected relevant IDs.
* calculate the metrics.
* calculates average scores.
* saves the results in a JSON report.





##### evaluation/answer\_evalutor.py :



&#x09;- it evaluates generated answers using an LLM as a judge.

&#x09;- this project uses the local Ollama model to evaluate the generated answer.



&#x09;- the evaluator receives: User question, retrieved context, generated answer

&#x09;- it asks the LLM judge to provide score for: faithfulness, answer relevancy  it then parses and validates the scores 

&#x09;-the scores are estimated from an LLM judge. They are not guaranteed to be objectively correct, so human review is important.





##### evaluation/run\_full\_evaluation.py : 



&#x09;-its purpose is to run both retrieval and answer evaluation together.

&#x09;- this is the main evaluation runner. It combines the complete evaluation process

&#x09;	its workflow is:

* loads the evaluation dataset
* runs the RAG pipeline for each question
* collects retrieved chunk IDs
* calculates retrieved metrics
* Evaluates the generated answers
* Calculates average metrics
* Saves the complete evaluation report

&#x09;



The final report is saved as:

&#x09;**evaluation/full\_evaluation\_results.json**





&#x09;



































































