from Helper_functions.download_data_functions import download_pdfs_from_page

files = download_pdfs_from_page(
    "https://mines.nrs.gov.bc.ca/mine/5fa1e4094635c865df00caab/docs",
    output_dir="Data/Gibraltar_Mine"
)

print("\nDownloaded files:")
for f in files:
    print(f)