import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
import os

client = chromadb.PersistentClient(path='./chroma_db_openai', settings=Settings(anonymized_telemetry=False))

# List all collections
print('Collections:', [c.name for c in client.list_collections()])

# Try to query with the embedding function
ef = OpenAIEmbeddingFunction(api_key=os.environ['OPENAI_API_KEY'], model_name='text-embedding-3-small')
col = client.get_collection('nasa_space_missions_text', embedding_function=ef)
print('Document count:', col.count())

# Test query
results = col.query(query_texts=['Apollo 11 mission'], n_results=2)
if results['documents'][0]:
    print('Query returned results:')
    print(results['documents'][0][0][:300])
else:
    print('EMPTY - no results found')
