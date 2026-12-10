from Helper_functions.build_and_save_retriever import build_and_save_retriever

search_kwargs = 3500

## example: copper mountain
# retriever_cmm_all, failed_pdfs = build_and_save_retriever(
#     data_dir="./Data/Copper_Mountain_Mine",
#     index_dir="./faiss_indexes/faiss_copper_mountain_index",
#     search_kwargs=search_kwargs,
#     chunk_size=1000,
#     chunk_overlap=200,
#     skip_first_pages=1,
#     top_frac=0.1,
#     bottom_frac=0.1,
# )

# # example: gibraltar
retriever_cmm_all, failed_pdfs = build_and_save_retriever(
    data_dir="./Data/Gibraltar_Mine",
    index_dir="./faiss_indexes/faiss_gibraltar_index",
    search_kwargs=search_kwargs,
    chunk_size=1000,
    chunk_overlap=200,
    skip_first_pages=1,
    top_frac=0.1,
    bottom_frac=0.1,
)