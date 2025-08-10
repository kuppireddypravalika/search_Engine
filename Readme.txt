Wikipedia Search Engine - Instructions
======================================

This search engine supports TF-IDF, BM25 ranking, and Topic Modeling over a subset of Wikipedia articles.

Setup Instructions
------------------

A. For Google Colab:
1. Upload the following files before running any cell:
   - Wikidataset2020.jsonl

   Use the left-hand panel in Colab:
   - Click the folder icon.
   - Click the Upload button and choose both files.

2. Run the cells in order. The first cell will install required libraries:
   !pip install nltk numpy scikit-learn

3. NLTK resource downloads (already included in the notebook):
   nltk.download('punkt')
   nltk.download('punkt_tab')
   nltk.download('stopwords')

4. Dataset path in Colab:
   - Ensure that Wikidataset2020.jsonl is in the same runtime directory as the notebook.
   - The code assumes the file is named exactly Wikidataset2020.jsonl.
   - No need to modify any path if uploaded correctly.

5. Run the final cell to begin using the search engine or use Run all option( that will execute all cells one by one).

=======================================================================================================================================================

B. For Local IDE (e.g., VSCode, Jupyter Notebook):
1. Make sure you have Python installed (preferably 3.8+).

2. Install required packages:
   pip install nltk numpy scikit-learn jupyter

3. Download NLTK resources:(ALready in code)
     import nltk
     nltk.download('punkt_tab')
     nltk.download('punkt')
     nltk.download('stopwords')

4. Place the dataset file Wikidataset2020.jsonl in the same directory as the search_engine.ipynb notebook.

5. Dataset path (LOCAL):
   - If in the same folder, the filename alone will work:
     with open('Wikidataset2020.jsonl')
   - If in a different location, modify the path accordingly:
     with open('path/to/Wikidataset2020.jsonl')
	 
6. Run the script using the command:
                            command: python search_engine.py

Make sure you are in the same folder where both search_engine.py and Wikidataset2020.jsonl are located.
After running, check that the generated inverted index files are created in the folder named inverted_indexes_txt within the same directory.


How to Use the Search Engine:
----------------------------
Once the program is running (either in Colab or locally), follow the interactive prompts in the terminal or notebook:

1.Enter a Search Query:  You will be asked to input a search query or special command:

Enter your search query (or 'quit' to exit or 'topics' for topic modeling): 
Example: machine learning, world war, mars, michigan,....(one at a time)

Choose a Search Algorithm
After entering your query, you’ll be prompted to choose a search method:

For Topic: give the query as "topic" you see the output of topic modelling here itself.


2.Choose search algorithm (TF-IDF, BM25, or Topic):
Example: bm25
Example: tfidf
example: topic


You can choose from the following options:

TF-IDF → Ranks documents based on the statistical importance of terms within and across documents.

BM25 → Uses a probabilistic model that improves ranking by considering document length and term frequency saturation.

Topic → Performs topic modeling (using NMF) to identify high-level themes across documents and shows representative examples.

View Results
Based on your selected algorithm, the program will display:

The top 10 relevant documents with their titles, relevance scores, and a short snippet, or

If you selected Topic, the top keywords for each topic along with sample documents associated with each topic.

Repeat or Exit:
--------------

After results are displayed, the search prompt will appear again. You can:

Enter a new query to perform another search

Type 'topics' to explore topics

Type 'quit' to exit the program



===================================================================================================================================================

Note:
- Ensure the dataset file is named Wikidataset2020.jsonl.
- Preprocessing includes tokenization, stopword removal, and stemming.
- If you're not seeing output, double-check that the dataset was loaded and the model was trained successfully.
