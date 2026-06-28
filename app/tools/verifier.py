import httpx
from rapidfuzz import fuzz
from typing import Optional

class QuoteVerifier:
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=10.0, follow_redirects=True)

    async def averify_quote(self, quote: str, source_url: str, threshold: float = 80.0) -> bool:
        if not source_url or not source_url.startswith("http"):
            return False
            
        try:
            response = await self.client.get(source_url)
            response.raise_for_status()
            text = response.text
            
            # Use partial_ratio to check if the quote is a substring of the document
            score = fuzz.partial_ratio(quote.lower(), text.lower())
            return score >= threshold
        except httpx.RequestError as e:
            print(f"Verifier failed to fetch {source_url}: {e}")
            # Mark as unverified rather than strictly false in the agent logic
            raise Exception("unverified")
        except Exception as e:
            print(f"Verifier encountered error for {source_url}: {e}")
            raise Exception("unverified")
