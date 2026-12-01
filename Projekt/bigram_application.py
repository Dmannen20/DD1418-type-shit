import math
import argparse
import codecs
from collections import defaultdict
import random
import re

STRIP_MAP = str.maketrans("åäöÅÄÖ", "aaoAAO")
#
#   This class reads a model, then applies the model onto a given textfiles,
#   thus replacing a and o with åäö
#

class Application(object):
    
    
    """
    This class generates words from a language model.
    """
    def __init__(self):
        
        self.candidates = defaultdict(list)

        # The mapping from words to identifiers.
        self.index = {}

        # The mapping from identifiers to words.
        self.word = {}

        # An array holding the unigram counts.
        self.unigram_count = {}

        # The bigram log-probabilities.
        self.bigram_prob = defaultdict(dict)

        # Number of unique words (word forms) in the training corpus.
        self.unique_words = 0

        # The total number of words in the training corpus.
        self.total_words = 0

        # The average log-probability (= the estimation of the entropy) of the test corpus.
        # Important that it is named self.logProb for the --check flag to work
        self.logProb = 0

        # The identifier of the previous word processed in the test corpus. Is -1 if the last word was unknown.
        self.last_index = -1

        # The fraction of the probability mass given to unknown words.
        self.lambda3 = 0.000001

        # The fraction of the probability mass given to unigram probabilities.
        self.lambda2 = 0.01 - self.lambda3

        # The fraction of the probability mass given to bigram probabilities.
        self.lambda1 = 0.99

        # The number of words processed in the test corpus.
        self.test_words_processed = 0


    def read_model(self,filename):
        """
        Reads the contents of the language model file into the appropriate data structures.

        :param filename: The name of the language model file.
        :return: True if the entire file could be processed, False otherwise.
        """

        try:
            with codecs.open(filename, 'r', 'utf-8') as f:
                self.unique_words, self.total_words = map(int, f.readline().strip().split(' '))
                # YOUR CODE HERE
                for q in range(self.unique_words):
                    # jag tog bort map(float osv) för det blev konstigt senare
                    row = f.readline().strip().split(' ')
                    idx = int(row[0])
                    self.index[row[1]] = idx # ordet är nyckeln. Vi assignar dess id
                    self.word[idx] = row[1]
                    self.unigram_count[row[1]] = int(row[2]) # ordet (row[1]) är nyckeln. 
                    word = row[1]
                    stripped = word.translate(STRIP_MAP)
                    self.candidates[stripped].append(word)
                    

                while True:
                    row = f.readline().strip().split(' ')
                    
                    if row[0] == '-1':
                        break
                    
                    prev_index = int(row[0])
                    current_index = int(row[1])
                    log_prob = float(row[2])
                    self.bigram_prob[prev_index][current_index] = log_prob

                return True
        except IOError:
            print("Couldn't find bigram probabilities file {}".format(filename))
            return False
        

    # Nice: nu kan vi söka INTERPOLERAD bigram sannolikhet med (sträng,sträng) ist för (index, index)
    def get_log_prob(self, prev_word, curr_word):
        """Beräknar interpolerad log-sannolikhet ln P(curr_word | prev_word)."""
        # 1. Slå upp bigram-sannolikheten via era ord-ID:n
        p_bi = 0.0
        prev_idx = self.index.get(prev_word)
        curr_idx = self.index.get(curr_word)

        if prev_idx is not None and curr_idx is not None:
            # Använd .get() så vi inte råkar skapa tomma dicts i defaultdict
            log_bi = self.bigram_prob.get(prev_idx, {}).get(curr_idx)
            if log_bi is not None:
                # Konvertera tillbaka från log-sannolikhet (byt till 10**log_bi om ni använde log10)
                p_bi = math.exp(log_bi)

        # 2. Unigram-sannolikheten
        p_uni = self.unigram_count.get(curr_word, 0) / self.total_words

        # 3. Linjär interpolation med era vikter och tillbaka till log-skala
        p = self.lambda1 * p_bi + self.lambda2 * p_uni + self.lambda3
        return math.log(p)
        






    def viterbi_sentence(self, stripped_tokens):
        """
        Tar en lista med avprickade tokens för EN mening (t.ex. ["det", "har", "huset", "."])
        och returnerar den mest sannolika återställda ordlistan.
        """
        if not stripped_tokens:
            return []

        # Kolla om er modellfil tränades med start- och slutmarkörer
        use_start = "<s>" in self.index
        use_end = "</s>" in self.index

        seq = list(stripped_tokens)
        if use_start:
            seq = ["<s>"] + seq
        if use_end:
            seq = seq + ["</s>"]

        scores = []
        backpointer = []

        # --- Steg 0 (första positionen) ---
        first_obs = seq[0]
        if use_start:
            scores.append({"<s>": 0.0})
        else:
            # Om modellen saknar <s> initierar vi första ordet med unigram-sannolikhet
            first_cands = self.candidates.get(first_obs, [first_obs])
            scores.append({
                w: math.log(self.lambda2 * (self.unigram_count.get(w, 0) / self.total_words) + self.lambda3)
                for w in first_cands
            })
        backpointer.append({})

        # --- Framåtloop genom resten av meningen ---
        for t in range(1, len(seq)):
            obs = seq[t]
            if obs == "</s>":
                curr_cands = ["</s>"]
            else:
                # Finns ordet inte i kandidaterna (OOV) behålls det avprickade ordet
                curr_cands = self.candidates.get(obs, [obs])

            curr_scores = {}
            curr_back = {}

            for curr_w in curr_cands:
                best_score = -math.inf
                best_prev = None

                for prev_w, prev_score in scores[t - 1].items():
                    score = prev_score + self.get_log_prob(prev_w, curr_w)
                    if score > best_score:
                        best_score = score
                        best_prev = prev_w

                curr_scores[curr_w] = best_score
                curr_back[curr_w] = best_prev

            scores.append(curr_scores)
            backpointer.append(curr_back)

        # --- Bakåtspårning från bästa slutord ---
        best_last = max(scores[-1], key=scores[-1].get)
        best_path = [best_last]

        curr = best_last
        for t in range(len(seq) - 1, 0, -1):
            curr = backpointer[t][curr]
            best_path.append(curr)

        best_path.reverse()

        # Plocka bort <s> och </s> innan vi returnerar
        start_i = 1 if use_start else 0
        end_i = -1 if use_end else len(best_path)
        return best_path[start_i:end_i]
    







# Återställa tillbaka de stora bokstäverna som vi har tolowrat
def match_case(original: str, restored: str) -> str:
    if original.isupper():
        return restored.upper()
    if original and original[0].isupper():
        return restored.capitalize()
    return restored
        
def main():
    # läsa modellen in i variablar:
    parser = argparse.ArgumentParser(description='App')
    parser.add_argument('--file', '-f', type=str, required=True, help='file with language model')
    parser.add_argument('--number_of_words', '-n', type=int, default=100)

    arguments = parser.parse_args()

    app = Application()
    app.read_model(arguments.file.strip())

    with open("val_stripped.txt", "r", encoding="utf-8") as f:

        # Fångar par av (token, exakt de blanksteg som följde i originaltexten)
        pairs = re.findall(r'(\w+|[^\w\s])(\s*)', f.read())
    mening = []
    spaces = []
    antal = 0

    for token, ws in pairs:
        mening.append(token)
        spaces.append(ws)
        if token in {".", "!", "?"}:
            restored_lower = app.viterbi_sentence([w.lower() for w in mening])
            restored = [match_case(orig, pred) for orig, pred in zip(mening, restored_lower)]

            # Klistra ihop varje återställt ord med sitt ursprungliga mellanslag
            print("".join(w + s for w, s in zip(restored, spaces)).strip())

            mening = []
            spaces = []
            antal += 1
            if antal == 30:
                break

if __name__ == "__main__":
    main()