import marimo

__generated_with = "0.15.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # Into Another Dimension - Embeddings
    ## Debugging Life #006
    ### Web-browser based IDE to play around with code - supplement to main post  

    [Substack link](https://demystifai.substack.com/p/0b285015-9d44-4aa4-abc3-d02647dd5306?postPreview=paid&updated=2025-09-04T10%3A55%3A09.900Z&audience=everyone&free_preview=false&freemail=true)  
    [DemystifAI blog link](https://demystifai.blog/en/blog)  
    [Github repo](https://github.com/TGusciora)

    Any questions, feel free to  <a href="mailto:tomasz@demystifai.blog" target="_blank">e-mail</a> me.  
    Have a challenge you want to brainstorm? Book a free consulting session on  <a href="https://calendly.com/tomasz-demystifai/30min?month=2025-09" target="_blank">Calendly</a>.  
    Also, if you fancy, follow me on [LinkedIn](https://www.linkedin.com/in/tgusciora/)

    """
    )
    return


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    import sys
    import warnings

    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    import spacy

    # importing small english model
    import en_core_web_sm

    import sklearn as sk
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    return CountVectorizer, TfidfVectorizer, np, pd, plt, spacy


@app.cell
def _(spacy):
    # Load spaCy small-sized (sm) english model
    nlp = spacy.load("en_core_web_sm")

    print(nlp.component_names)
    print(nlp.config)
    return (nlp,)


@app.cell
def _(nlp):
    # Process a text
    doc = nlp(
        "If you're in Los Angeles, your next pizza will be delivered by Tim Cook from Apple for 1mln USD"
    )
    explain_dict = []
    # Iterate over the tokens
    print("Parts of speech per token:")
    for token in doc:
        # Print the text and the predicted part-of-speech tag
        print(token.text, token.pos_)
        explain_dict.append(token.pos_)
    print("\n")
    return doc, explain_dict


@app.cell
def _(doc, explain_dict):
    print('Word dependencies per token:')
    for dep in doc:
        print(dep.text, dep.pos_, dep.dep_, dep.head.text)
        explain_dict.append(dep.dep_)
    print('\n')
    return


@app.cell
def _(doc, explain_dict):
    print('Recognized entities:')
    for ent in doc.ents:
        # Print the entity text and its label
        print(ent.text, ent.label_)
        explain_dict.append(ent.label_)
    print('\n')
    return


@app.cell
def _(explain_dict, spacy):
    for item in set(explain_dict):
        print(f"{item}: {spacy.explain(item)}")
    return


@app.cell
def _(nlp):
    # Declare analyzed words
    corpus = ["King is a man.", "Queen is a woman.", "Pizza is pizza, pizza."]
    docs = [nlp(text) for text in corpus]
    # print recognized words
    print(docs)
    # lowercase & drop punctuation
    # naive tokenization (word by word)
    tokenized = [
        [token.text.lower() for token in doc if token.is_alpha] for doc in docs
    ]
    print("Tokenized:", tokenized)
    return corpus, tokenized


@app.cell
def _(corpus, pd):
    # Create a dataframe with sentence and pizza binary variable

    # Create the dataframe directly from the corpus
    df = pd.DataFrame({
        'sentence': corpus,
        'pizza': [1 if 'pizza' in sentence.lower() else 0 for sentence in corpus],
        'trebuchet': [1 if 'trebuchet' in sentence.lower() else 0 for sentence in corpus]
    })

    print("DataFrame with sentence and pizza binary variable:")
    print(df)
    return


@app.cell
def _(corpus, np, pd, tokenized):
    # One-Hot Encoding of SENTENCES
    # Use the tokenized sentences directly
    # Create a vocabulary of all unique words in the tokenized corpus
    vocab = sorted(set(word for doc in tokenized for word in doc))

    # Create one-hot encoding for each sentence
    ohe_matrix = np.zeros((len(tokenized), len(vocab)), dtype=int)

    for i, doc2 in enumerate(tokenized):
        for word in doc2:
            if word in vocab:
                ohe_matrix[i, vocab.index(word)] = 1

    # Create DataFrame with sentence column and one-hot encoded words
    df_ohe_words = pd.DataFrame(ohe_matrix, columns=vocab)
    df_ohe_words.insert(0, 'sentence', corpus)  # Add sentence column at the beginning
    print("\nOne-hot encoding (each row=sentence, each column=word):")
    print(df_ohe_words)
    return


@app.cell
def _(CountVectorizer, corpus):
    # Bag-of-Words with CountVectorizer
    # RegEx pattern - extract all words, erase punctuation and white spaces
    vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    X_bow = vectorizer.fit_transform(corpus)
    print("Vocabulary:", vectorizer.vocabulary_)
    print("BOW matrix:\n", X_bow.toarray())
    return


@app.cell
def _(corpus, np):
    # Custom TF-IDF implementation without external packages
    def custom_tfidf(corpus, normalize=False):
        """
        Calculate TF-IDF vectors for a corpus without using sklearn.
    
        Args:
            corpus: List of documents (strings)
            normalize: Boolean to apply L2 normalization
    
        Returns:
            tfidf_matrix: 2D numpy array with TF-IDF values
            vocabulary: List of unique words
        """
        # Step 1: Preprocess and tokenize
        documents = []
        for doc in corpus:
            # Convert to lowercase and split into words
            words = doc.lower().split()
            # Remove punctuation and filter out empty strings
            words = [word.strip('.,!?;:()[]{}"\'-') for word in words]
            words = [word for word in words if word]
            documents.append(words)
    
        # Step 2: Build vocabulary
        vocabulary = sorted(set(word for doc in documents for word in doc))
        # adding test word not existing in the corpus - commented out for comparison at the end
        # vocabulary.append('trebuchet')
        vocab_to_idx = {word: idx for idx, word in enumerate(vocabulary)}
    
        # Step 3: Calculate document frequency (DF)
        df = np.zeros(len(vocabulary))
        for doc in documents:
            unique_words = set(doc)
            for word in unique_words:
                if word in vocab_to_idx:
                    df[vocab_to_idx[word]] += 1
    
        # Step 4: Calculate TF-IDF matrix
        N = len(documents)  # Total number of documents
        tfidf_matrix = np.zeros((N, len(vocabulary)))
        tfidf_matrix_org = np.zeros((N, len(vocabulary)))
    
        for doc_idx, doc in enumerate(documents):
            # Calculate term frequency (TF) for this document
            word_counts = {}
            for word in doc:
                word_counts[word] = word_counts.get(word, 0) + 1
        
            # Calculate TF-IDF for each word in this document
            for word, count in word_counts.items():
                if word in vocab_to_idx:
                    word_idx = vocab_to_idx[word]
                    # TF: term frequency in document
                    tf = count / len(doc)
                    # IDF: inverse document frequency with smooth_idf=True formula
                    idf = np.log((1 + N) / (1 + df[word_idx])) + 1
                    idf_org = np.log( N / (1 + df[word_idx]) + 1)
                    # TF-IDF = TF * IDF
                    tfidf_matrix[doc_idx, word_idx] = tf * idf
                    tfidf_matrix_org[doc_idx, word_idx] = tf * idf_org
    
        # Step 5: Apply L2 normalization if requested
        if normalize:
            # Calculate L2 norm for each document vector
            norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
            # Avoid division by zero
            norms = np.where(norms == 0, 1, norms)
            # Normalize: tf-idf_normalized(t,d) = tf-idf(t,d) / ||tf-idf_vector(d)||₂
            tfidf_matrix = tfidf_matrix / norms
            tfidf_matrix_org = tfidf_matrix_org / norms
    
        return tfidf_matrix, tfidf_matrix_org, vocabulary

    # Apply custom TF-IDF to our corpus (both normalized and non-normalized)
    custom_tfidf_matrix, custom_tfidf_matrix_org, custom_vocab = custom_tfidf(corpus, normalize=False)
    custom_tfidf_normalized, custom_tfidf_matrix_org_normalized, _ = custom_tfidf(corpus, normalize=True)

    print("Custom TF-IDF implementation:")
    print("TF-IDF matrix (non-normalized):")
    print("sklearn IDF formula:")
    print(custom_tfidf_matrix)
    print("Using original IDF formula:")
    print(custom_tfidf_matrix_org)
    print(f"\nTF-IDF matrix (L2 normalized):")
    print("sklearn IDF formula:")
    print(custom_tfidf_normalized)
    print("Using original IDF formula:")
    print(custom_tfidf_matrix_org_normalized)
    print(f"\nVocabulary ({len(custom_vocab)} words): {custom_vocab}")

    # Verify normalization: each document vector should have L2 norm = 1 (except zero vectors)
    print(f"\nL2 norms of normalized document vectors:")
    norms_normalized = np.linalg.norm(custom_tfidf_normalized, axis=1)
    for i2, norm in enumerate(norms_normalized):
        print(f"Document {i2}: {norm:.6f}")

    # Analysis: To get the same results with CountVectorizer + TfidfTransformer
    # Based on the custom implementation, we need these parameters:

    # CountVectorizer parameters to match custom preprocessing:
    # - lowercase=True (matches doc.lower())
    # - token_pattern=r"(?u)\b\w+\b" (matches word extraction)
    # - No stop_words (custom doesn't remove stop words)
    # - No min_df/max_df filtering (custom keeps all words)

    # TfidfTransformer parameters to match custom TF-IDF calculation:
    # - smooth_idf=True (matches np.log((1 + N) / (1 + df[word_idx])) + 1)
    # - norm='l2' for normalized version, norm=None for non-normalized
    # - use_idf=True (default, matches custom IDF calculation)
    # - sublinear_tf=False (default, matches custom TF calculation)

    print("\nEquivalent sklearn pipeline:")
    print("CountVectorizer(lowercase=True, token_pattern=r'(?u)\\b\\w+\\b')")
    print("TfidfTransformer(smooth_idf=True, norm='l2')  # for normalized version")
    print("TfidfTransformer(smooth_idf=True, norm=None)  # for non-normalized version")
    return (custom_tfidf,)


@app.cell
def _(TfidfVectorizer, custom_tfidf):
    core = ["I like pizza.", "Pizza is great with pineapples.","Pizza, pizza, pizza"]
    custom_tfidf_matrix2, custom_tfidf_matrix_org2, custom_vocab2 = custom_tfidf(core, normalize=True)
    print(custom_vocab2)
    print(custom_tfidf_matrix2)

    vectorizer_tfidf = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", smooth_idf=True, norm='l2')
    X_tfidf = vectorizer_tfidf.fit_transform(core)
    print("\nTF-IDF matrix:\n", X_tfidf.toarray())
    print("TF-IDF features (vocabulary):", vectorizer_tfidf.get_feature_names_out())
    return X_tfidf, custom_tfidf_matrix2


@app.cell
def _(X_tfidf, custom_tfidf_matrix2, np):
    # Compare with sklearn implementation for verification
    print("\nVerification - Comparing with sklearn TF-IDF:")
    print("Custom TF-IDF matrix shape:", custom_tfidf_matrix2.shape)
    print("Sklearn TF-IDF matrix shape:", X_tfidf.shape)
    print("Matrices are equal:", np.allclose(custom_tfidf_matrix2, X_tfidf.toarray(), atol=1e-6))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""### Bonus: Check how different logarithm bases and functions affect function value range""")
    return


@app.cell
def _(np, plt):

    # Create data and subplots
    df_values = np.linspace(0, 1000, 1000)
    N_values = [1, 10, 50, 100, 500, 1000]
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('IDF Formulas Comparison: sklearn vs Original with Different Logarithm Bases', fontsize=16, fontweight='bold')

    # Define formulas and titles
    formulas = [
        (lambda N, df: np.log((1 + N) / (1 + df)) + 1, 'sklearn IDF Formula: ln((1+N)/(1+df)) + 1'),
        (lambda N, df: np.log(N / (1 + df) + 1), 'Original IDF Formula: ln(N/(1+df) + 1)'),
        (lambda N, df: np.log10((1 + N) / (1 + df)) + 1, 'sklearn IDF Formula: log₁₀((1+N)/(1+df)) + 1'),
        (lambda N, df: np.log10(N / (1 + df) + 1), 'Original IDF Formula: log₁₀(N/(1+df) + 1)')
    ]

    # Plot all subplots
    for idx, (formula, title) in enumerate(formulas):
        ax = axes[idx//2, idx%2]
        for i3, N in enumerate(N_values):
            ax.plot(df_values, formula(N, df_values), color=colors[i3], label=f'N={N}', linewidth=2)
    
        ax.set_title(title)
        ax.set_xlabel('df[word_idx]')
        ax.set_ylabel('IDF Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1000)
        ax.set_ylim(-4, 8)

    plt.tight_layout()
    plt.show()
    return


if __name__ == "__main__":
    app.run()
