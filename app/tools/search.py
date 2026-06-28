import abc
import os
import urllib.parse
from typing import List, Dict, Any
import httpx
from pydantic import BaseModel
import xml.etree.ElementTree as ET
from app.core.config import get_search_config

class SearchResult(BaseModel):
    title: str
    url: str
    content: str
    raw_content: str = ""

class BaseSearchTool(abc.ABC):
    @abc.abstractmethod
    async def asearch(self, query: str, num_results: int = 5) -> List[SearchResult]:
        pass

class TavilySearchTool(BaseSearchTool):
    def __init__(self):
        config = get_search_config()
        if not config.tavily_api_key:
            raise ValueError("Tavily API key is not set")
        self.api_key = config.tavily_api_key.get_secret_value()

    async def asearch(self, query: str, num_results: int = 5) -> List[SearchResult]:
        url = "https://api.tavily.com/search"
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "advanced",
            "include_raw_content": True,
            "max_results": num_results
        }
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                results = []
                for item in data.get("results", []):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        content=item.get("content", ""),
                        raw_content=item.get("raw_content", "") or item.get("content", "")
                    ))
                return results
        except Exception as e:
            print(f"Tavily search failed: {e}")
            return []

class ArxivSearchTool(BaseSearchTool):
    async def asearch(self, query: str, num_results: int = 5) -> List[SearchResult]:
        encoded_query = urllib.parse.quote(query)
        url = f"https://export.arxiv.org/api/query?search_query=all:{encoded_query}&start=0&max_results={num_results}"
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                response = await client.get(url)
                response.raise_for_status()
                root = ET.fromstring(response.text)
                
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                results = []
                for entry in root.findall("atom:entry", ns):
                    title = entry.find("atom:title", ns).text
                    summary = entry.find("atom:summary", ns).text
                    id_el = entry.find("atom:id", ns)
                    url = id_el.text if id_el is not None else ""
                    
                    results.append(SearchResult(
                        title=title.strip().replace("\n", " ") if title else "",
                        url=url,
                        content=summary.strip().replace("\n", " ") if summary else "",
                        raw_content=summary.strip().replace("\n", " ") if summary else ""
                    ))
                return results
        except Exception as e:
            print(f"ArXiv search failed: {e}")
            return []

class MockSearchTool(BaseSearchTool):
    async def asearch(self, query: str, num_results: int = 5) -> List[SearchResult]:
        return [
            SearchResult(
                title="Mocked Search Result",
                url="https://example.com/mock",
                content=f"This is a mock result for {query}.",
                raw_content=f"This is the raw mock content for {query}. It contains details."
            )
        ]
