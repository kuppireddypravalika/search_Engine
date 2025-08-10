import json
import os
import re
from collections import defaultdict
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import math
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
WORD_PATTERN = re.compile(r"\b[a-zA-Z]+\b")

#-----------------------LOAD THE WIKI DATA-----------------------------#

def load_data_from_file(filepath):
    data_entries = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data_entries.append(json.loads(line.strip()))
                except json.JSONDecodeError as e:
                    print(f"Error decoding JSON on line: {line.strip()}")
                    print(f"Error details: {e}")
    except Exception as e:
        print(f"Error reading file {filepath}: {e}")
    return data_entries

#--------------------------PRE PROCESSING-------------------------------#

def preprocess_text(text):
    text = text.lower()
    tokens = WORD_PATTERN.findall(text)
    tokens = [token for token in tokens if token not in stop_words]
    tokens = [stemmer.stem(token) for token in tokens]
    return tokens

#-----------------------------------INVERTED INDEX -----------------------#

def build_inverted_index_and_tokens(data):
    inverted_index = defaultdict(lambda: defaultdict(int))
    doc_tokens = []
    for index, item in enumerate(data):
        if 'id' in item and 'title' in item and 'paragraphs' in item and isinstance(item['paragraphs'], list):
            title_tokens = preprocess_text(item['title'])
            paragraph_tokens = []
            for paragraph in item['paragraphs']:
                if isinstance(paragraph, str):
                    paragraph_tokens.extend(preprocess_text(paragraph))
            all_tokens = title_tokens + paragraph_tokens
            doc_tokens.append(all_tokens)
            tf = defaultdict(int)
            for token in all_tokens:
                tf[token] += 1
            for token, freq in tf.items():
                inverted_index[token][index] = freq
        else:
            doc_tokens.append([])
    return inverted_index, doc_tokens

#-------------------------------STORING RESULTS OF INVERTED INDEX IN ALPHABETICAL ORDER------------------------

def save_inverted_index(inverted_index, folder="inverted_indexes_txt"):
    os.makedirs(folder, exist_ok=True)
    word_code = 1
    alphabet_files = defaultdict(list)
    for word in sorted(inverted_index):
        postings = inverted_index[word]
        letter = word[0]
        line = f"{word_code:05d} {word} {len(postings)}"
        for doc_id, tf in postings.items():
            line += f" ({doc_id},{tf})"
        alphabet_files[letter].append(line)
        word_code += 1
    for letter, lines in alphabet_files.items():
        with open(os.path.join(folder, f"{letter}.txt"), 'w') as f:
            f.write("\n".join(lines))

#-------------------------------Saving tokens for later use -------------

def save_doc_tokens(doc_tokens, filename="doc_tokens.json"):
    with open(filename, 'w') as f:
        json.dump(doc_tokens, f)

def load_doc_tokens(filename="doc_tokens.json"):
    with open(filename, 'r') as f:
        return json.load(f)


#=================TF-IDF =========================================

def calculate_tf(tokens):
    tf = defaultdict(int)
    for token in tokens:
        tf[token] += 1
    return tf

def calculate_idf(inverted_index, total_documents):
    idf = {}
    for term, doc_ids in inverted_index.items():
        idf[term] = math.log((total_documents - len(doc_ids) + 0.5) / (len(doc_ids) + 0.5)) + 1
    return idf

def score_document_tfidf(query_tokens, document_tokens, idf):
    score = 0
    query_tf = calculate_tf(query_tokens)
    document_tf = calculate_tf(document_tokens)
    for term in query_tokens:
        if term in document_tf and term in idf:
            score += query_tf[term] * document_tf[term] * idf[term]
    return score


#================= BM25 =============================================

def calculate_bm25_score(query_tokens, document_tokens, doc_length, avg_doc_length, idf_values, k1=1.2, b=0.75):
    score = 0
    term_frequencies = calculate_tf(document_tokens)
    query_tf = calculate_tf(query_tokens)
    for term in query_tokens:
        if term in term_frequencies and term in idf_values:
            tf = term_frequencies[term]
            idf = idf_values[term]
            numerator = idf * tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (doc_length / avg_doc_length))
            score += query_tf[term] * (numerator / denominator)
    return score

def search_tfidf(query, doc_tokens, inverted_index):
    processed_query = preprocess_text(query)
    results = []
    total_documents = len(doc_tokens)
    idf = calculate_idf(inverted_index, total_documents)
    for index, tokens in enumerate(doc_tokens):
        score = score_document_tfidf(processed_query, tokens, idf)
        if score > 0:
            results.append({'index': index, 'score': score})
    results.sort(key=lambda x: x['score'], reverse=True)
    return results

def search_bm25(query, doc_tokens, inverted_index):
    processed_query = preprocess_text(query)
    results = []
    total_documents = len(doc_tokens)
    avg_doc_length = sum(len(doc) for doc in doc_tokens) / total_documents if total_documents > 0 else 0
    idf_values = calculate_idf(inverted_index, total_documents)
    for index, tokens in enumerate(doc_tokens):
        score = calculate_bm25_score(processed_query, tokens, len(tokens), avg_doc_length, idf_values)
        if score > 0:
            results.append({'index': index, 'score': score})
    results.sort(key=lambda x: x['score'], reverse=True)
    return results


#==========================================TOPIC MODELLING=========================================

def topic_modeling_from_tokens(doc_tokens, raw_data, num_topics=5, top_n_docs=3):
    documents = [" ".join(tokens) for tokens in doc_tokens]
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    X = vectorizer.fit_transform(documents)
    nmf = NMF(n_components=num_topics, random_state=42)
    W = nmf.fit_transform(X)
    H = nmf.components_
    feature_names = vectorizer.get_feature_names_out()

    for topic_idx, topic in enumerate(H):
        print(f"\nTopic {topic_idx + 1}:")
        top_keywords = [feature_names[i] for i in topic.argsort()[:-11:-1]]
        print("Keywords:", ", ".join(top_keywords))

        top_doc_indices = W[:, topic_idx].argsort()[::-1][:top_n_docs]
        for idx in top_doc_indices:
            title = raw_data[idx]['title']
            snippet = raw_data[idx]['paragraphs'][0][:200] + "..." if raw_data[idx]['paragraphs'] else ""
            print(f" - {title}: {snippet}")

if __name__ == "__main__":
    filepath = "Wikidataset2020.jsonl"
    wikidata_entries = load_data_from_file(filepath)

    if wikidata_entries:
        print("Building and saving inverted index and tokens .......")
        index, doc_tokens = build_inverted_index_and_tokens(wikidata_entries)
        save_inverted_index(index)
        save_doc_tokens(doc_tokens)

        doc_tokens = load_doc_tokens()

        while True:
            user_input = input("\nEnter your search query (or 'quit' to exit or 'topics' for topic modeling): ").strip().lower()

            if user_input == 'quit':
                break

            if user_input == 'topics' or user_input == 'topic':
                topic_modeling_from_tokens(doc_tokens, wikidata_entries)
                continue

            user_query = user_input
            algorithm_choice = input("Choose search algorithm (TF-IDF, BM25, or Topic): ").strip().lower()

            if algorithm_choice == 'topic':
                topic_modeling_from_tokens(doc_tokens, wikidata_entries)
                continue
            elif algorithm_choice == 'tfidf':
                results = search_tfidf(user_query, doc_tokens, index)
                print("\nSearch Results (TF-IDF):")
            elif algorithm_choice == 'bm25':
                results = search_bm25(user_query, doc_tokens, index)
                print("\nSearch Results (BM25):")
            else:
                print("Invalid algorithm choice.")
                continue

            if results:
                for i, result in enumerate(results[:10]):
                    doc = wikidata_entries[result['index']]
                    print(f"{i+1}. ID: {doc.get('id', 'N/A')}, Title: {doc['title']}, Score: {result['score']:.4f}")
                    if 'paragraphs' in doc and doc['paragraphs']:
                        print(doc['paragraphs'][0][:200] + "...")
                    else:
                        print("No paragraph content available.")
                    print("-" * 30)
            else:
                print("No results found.")
    else:
        print("No data loaded. Please ensure the file path is correct.")
