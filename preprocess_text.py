import glob
import os
import re
import string

import nltk
import tqdm
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

nltk.download("stopwords")
nltk.download('punkt_tab')

CONTRACTIONS = {
    "ain't": "am not",
    "aren't": "are not",
    "can't": "cannot",
    "can't've": "cannot have",
    "'cause": "because",
    "could've": "could have",
    "couldn't": "could not",
    "couldn't've": "could not have",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hadn't've": "had not have",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'd've": "he would have",
    "he'll": "he will",
    "he's": "he is",
    "how'd": "how did",
    "how'll": "how will",
    "how's": "how is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is",
    "let's": "let us",
    "ma'am": "madam",
    "mayn't": "may not",
    "might've": "might have",
    "mightn't": "might not",
    "must've": "must have",
    "mustn't": "must not",
    "needn't": "need not",
    "oughtn't": "ought not",
    "shan't": "shall not",
    "sha'n't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "should've": "should have",
    "shouldn't": "should not",
    "that'd": "that would",
    "that's": "that is",
    "there'd": "there had",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what'll": "what will",
    "what're": "what are",
    "what's": "what is",
    "what've": "what have",
    "where'd": "where did",
    "where's": "where is",
    "who'll": "who will",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
}
NEGATIONS_PATTERN = re.compile(r"\b(" + "|".join(CONTRACTIONS.keys()) + r")\b")
PUNCTUATIONS = string.punctuation
SINGLE_LETTER_WORDS_PATTERN = re.compile(r"(?<![\w\-])\w(?![\w\-])")
BLANK_SPACES_PATTERN = re.compile(r"\s{2,}|\t")
STOPWORDS = set(stopwords.words("english"))


def handle_contractions(text):
    return re.sub(pattern=NEGATIONS_PATTERN, repl="", string=text)


def remove_punctuation(text):
    return text.translate(str.maketrans("", "", PUNCTUATIONS))


def remove_single_letter_words(text):
    return re.sub(pattern=SINGLE_LETTER_WORDS_PATTERN, repl="", string=text)


def remove_numbers(text):
    text_list = text.split(" ")
    for tex in text_list:
        if tex.isnumeric():
            text_list.remove(tex)
    return " ".join(text_list)


def remove_stopwords(text):
    tex = nltk.word_tokenize(text)
    new_sentence = []
    for w in tex:
        if w not in STOPWORDS:
            new_sentence.append(w)
    return " ".join(new_sentence)


def remove_blank_spaces(text):
    return re.sub(pattern=BLANK_SPACES_PATTERN, repl=" ", string=text)


def sent_tokenize_(text):
    sents = sent_tokenize(text)
    sents_filtered = []
    for s in sents:
        sents_filtered.append(s)
    return " ".join(sents_filtered)


def word_tokenize_(text):
    text = text.split()
    sentences_cleaned = []
    for sent in text:
        words = word_tokenize(sent)
        words = [w.lower() for w in words]
        sentences_cleaned.append(" ".join(words))
    return " ".join(sentences_cleaned)


def cleanup_sentences(text):
    sentences = sent_tokenize_(text)
    sentences_cleaned = []
    for sent in sentences:
        words = word_tokenize(sent)
        words = [w.lower() for w in words]
        sentences_cleaned.append(" ".join(words))
    return sentences_cleaned


def to_lower(text):
    return text.lower()


def clean(text):
    text = handle_contractions(text)
    text = remove_punctuation(text)
    text = remove_single_letter_words(text)
    text = remove_blank_spaces(text)
    text = sent_tokenize_(text)
    text = remove_stopwords(text)
    text = word_tokenize_(text)
    text = to_lower(text).strip()
    return text


if __name__ == "__main__":
    DATA_DIR = "Data/data/text"
    SAVE_DIR = "Data/preprocessed/text"
    os.makedirs(SAVE_DIR, exist_ok=True)
    text_list = sorted(glob.glob(os.path.join(DATA_DIR, "*.txt")))
    for t_path in tqdm.tqdm(text_list, desc="[INFO] Preprocessing Text :: {0} :"):
        with open(t_path) as f:
            with open(os.path.join(SAVE_DIR, os.path.basename(t_path)), 'w') as f1:
                f1.write(clean(f.read()))
