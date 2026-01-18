import nltk 
from transformers import AutoTokenizer

nltk.download("punkt")

class RecursiveChunker:
    def __init__(self  , model_name="BAAI/bge-m3", max_tokens=300, overlap=40):
        self.tokinzer = AutoTokenizer.from_pretrained(model_name)
        self.max_tokens = max_tokens
        self.overlap = overlap

    def token_len(self , text):
        return len(self.tokinzer.encode(text , add_special_tokens=False))
    
    def split_sentences(self , text) :
        return nltk.sent_tokenize(text)
    
    def chunk_text(self, text):
        paras = text.split("\n")
        chunks = []
        current_chunk = ''

        for para in paras :
            if self.token_len(current_chunk + ' ' + para) < self.max_tokens :
                current_chunk += ' ' + para

            else : 
                if current_chunk :
                    chunks.append(current_chunk.strip())

                sentences = self.split_sentences(para)
                temp = ''

                for sent in sentences :
                    if self.token_len(temp + ' ' + para) < self.max_tokens :
                        temp += ' ' + sent

                    else : 
                        chunks.append(temp.strip())
                        temp = sent
                current_chunk = temp

        if current_chunk:
            chunks.append(current_chunk.strip())

        return self.add_overlap(chunks)

    def add_overlap(self, chunks):
            overlapped = []
            for i, chunk in enumerate(chunks):
                if i == 0:
                    overlapped.append(chunk)
                else:
                    prev = chunks[i-1]
                    prev_tokens = self.tokenizer.encode(prev, add_special_tokens=False)
                    overlap_tokens = prev_tokens[-self.overlap:]
                    overlap_text = self.tokenizer.decode(overlap_tokens)
                    overlapped.append(overlap_text + " " + chunk)
            return overlapped