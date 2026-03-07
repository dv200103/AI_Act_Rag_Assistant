import os
import requests

# Official EU Council URL for the EU AI Act in English (PDF)
PDF_URL = "https://data.consilium.europa.eu/doc/document/PE-24-2024-INIT/en/pdf"
PDF_PATH = "eu_ai_act.pdf"

def download_pdf(url=PDF_URL, save_path=PDF_PATH):
    print(f"Downloading EU AI Act from {url}...")
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    try:
        response = requests.get(url, headers=headers, stream=True)
        response.raise_for_status() # Raise an exception for bad status codes
        
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Successfully downloaded to {save_path}")
    except requests.exceptions.RequestException as e:
        print(f"Error downloading the PDF: {e}")

def main():
    download_pdf()

if __name__ == "__main__":
    main()
