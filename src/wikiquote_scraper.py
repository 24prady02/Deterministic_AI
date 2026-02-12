"""
WikiQuote Knowledge Graph Scraper
Scrapes WikiQuote to build a knowledge graph for Hopfield network
"""
import requests
from bs4 import BeautifulSoup
import json
import time
import networkx as nx
from typing import List, Dict, Tuple, Optional
from urllib.parse import quote, urljoin
import re
from collections import defaultdict


class WikiQuoteScraper:
    """Scrape WikiQuote to build knowledge graph"""
    
    def __init__(self, base_url: str = "https://en.wikiquote.org/wiki/"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.graph = nx.MultiDiGraph()
        self.quotes_data = []
    
    def scrape_person_page(self, person_name: str) -> Dict:
        """
        Scrape a person's WikiQuote page
        
        Returns:
            Dict with 'name', 'quotes', 'topics', 'related_people'
        """
        url = self.base_url + quote(person_name.replace(' ', '_'))
        print(f"  Fetching: {url}")
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            print(f"  Status: {response.status_code} - Successfully fetched page")
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract quotes - WikiQuote structure: quotes are in <ul><li> within <dl><dd>
            quotes = []
            import re
            
            # Method 1: Find quote blocks - WikiQuote uses <dd> tags for quote content
            quote_blocks = soup.find_all('dd')
            for dd in quote_blocks:
                # Get text from this block
                text = dd.get_text(separator=' ', strip=True)
                # Remove citations [1], [2], etc.
                text = re.sub(r'\[\d+\]', '', text)
                # Remove navigation elements
                text = re.sub(r'QuotesToggle|Quotes subsection', '', text, flags=re.IGNORECASE)
                # Clean up whitespace
                text = ' '.join(text.split())
                
                # Filter: must be substantial quote
                if (len(text) > 40 and 
                    not text.startswith('[') and 
                    'edit' not in text.lower() and
                    'disambiguation' not in text.lower() and
                    'redirect' not in text.lower() and
                    not text.replace(' ', '').isdigit()):  # Not just numbers
                    quotes.append(text)
            
            # Method 2: Also check <li> elements directly (some quotes are in lists)
            list_items = soup.find_all('li')
            for li in list_items:
                text = li.get_text(separator=' ', strip=True)
                text = re.sub(r'\[\d+\]', '', text)
                text = re.sub(r'QuotesToggle|Quotes subsection', '', text, flags=re.IGNORECASE)
                text = ' '.join(text.split())
                
                if (len(text) > 40 and 
                    not text.startswith('[') and 
                    'edit' not in text.lower() and
                    not text.replace(' ', '').isdigit() and
                    text not in quotes):
                    quotes.append(text)
            
            # Method 3: Check <p> tags for standalone quotes
            paragraphs = soup.find_all('p')
            for p in paragraphs:
                text = p.get_text(separator=' ', strip=True)
                text = re.sub(r'\[\d+\]', '', text)
                text = ' '.join(text.split())
                
                if (len(text) > 40 and 
                    not text.startswith('[') and 
                    'edit' not in text.lower() and
                    any(char in text for char in ['"', "'", '—']) and
                    text not in quotes):
                    quotes.append(text)
            
            # Remove duplicates and sort by length (longer quotes are usually better)
            quotes = list(dict.fromkeys(quotes))  # Preserves order, removes duplicates
            quotes.sort(key=len, reverse=True)
            
            # Extract topics/themes (from section headers)
            topics = []
            headers = soup.find_all(['h2', 'h3'])
            for header in headers:
                text = header.get_text(strip=True)
                if text and text not in ['Contents', 'Navigation', 'References']:
                    topics.append(text)
            
            # Extract related people (from links)
            related_people = []
            links = soup.find_all('a', href=True)
            for link in links:
                href = link.get('href', '')
                if '/wiki/' in href and person_name.lower() not in href.lower():
                    related = href.split('/wiki/')[-1].replace('_', ' ')
                    if related and len(related) < 50:  # Reasonable name length
                        related_people.append(related)
            
            return {
                'name': person_name,
                'quotes': quotes[:20],  # Limit to 20 quotes
                'topics': topics[:10],
                'related_people': list(set(related_people))[:10],
                'url': url
            }
        
        except Exception as e:
            print(f"Error scraping {person_name}: {e}")
            return {
                'name': person_name,
                'quotes': [],
                'topics': [],
                'related_people': [],
                'url': url,
                'error': str(e)
            }
    
    def scrape_multiple_people(self, person_names: List[str], delay: float = 1.0) -> List[Dict]:
        """Scrape multiple people's pages"""
        results = []
        
        for name in person_names:
            print(f"Scraping {name}...")
            data = self.scrape_person_page(name)
            results.append(data)
            self.quotes_data.append(data)
            time.sleep(delay)  # Be respectful
        
        return results
    
    def build_knowledge_graph(self, people_data: List[Dict]) -> nx.MultiDiGraph:
        """
        Build knowledge graph from scraped data
        
        Nodes: People, Quotes, Topics
        Edges: said_by, related_to, about_topic
        """
        G = nx.MultiDiGraph()
        
        # Add person nodes
        for person_data in people_data:
            person_name = person_data['name']
            G.add_node(person_name, type='person', **person_data)
            
            # Add quote nodes and connect to person
            for i, quote in enumerate(person_data.get('quotes', [])):
                quote_id = f"{person_name}_quote_{i}"
                G.add_node(quote_id, type='quote', text=quote, person=person_name)
                G.add_edge(person_name, quote_id, edge_type='said', weight=1.0)
            
            # Add topic nodes
            for topic in person_data.get('topics', []):
                if topic:
                    G.add_node(topic, type='topic')
                    G.add_edge(person_name, topic, edge_type='about', weight=1.0)
            
            # Add related people edges
            for related in person_data.get('related_people', []):
                if related and related in [p['name'] for p in people_data]:
                    G.add_edge(person_name, related, edge_type='related_to', weight=0.5)
        
        # Add semantic edges between quotes (similarity-based, will be computed later)
        # Add entity-based edges (quotes mentioning same people)
        quote_nodes = [n for n in G.nodes() if G.nodes[n].get('type') == 'quote']
        for i, q1 in enumerate(quote_nodes):
            for j, q2 in enumerate(quote_nodes):
                if i < j:
                    # Check if quotes mention same entities
                    text1 = G.nodes[q1].get('text', '').lower()
                    text2 = G.nodes[q2].get('text', '').lower()
                    
                    # Simple entity overlap
                    words1 = set(re.findall(r'\b[A-Z][a-z]+\b', text1))
                    words2 = set(re.findall(r'\b[A-Z][a-z]+\b', text2))
                    overlap = words1.intersection(words2)
                    
                    if len(overlap) > 0:
                        G.add_edge(q1, q2, edge_type='entity_overlap', weight=len(overlap))
        
        self.graph = G
        return G
    
    def get_paragraphs_for_hopfield(self) -> List[Dict]:
        """
        Convert graph to paragraph format for Hopfield encoder
        
        Returns:
            List of dicts with 'title', 'paragraph_id', 'text'
        """
        paragraphs = []
        
        # Convert person nodes to paragraphs
        for node in self.graph.nodes():
            node_data = self.graph.nodes[node]
            node_type = node_data.get('type', 'unknown')
            
            if node_type == 'person':
                # Create paragraph from person info
                quotes = node_data.get('quotes', [])
                topics = node_data.get('topics', [])
                
                text_parts = [f"{node} is known for:"]
                if topics:
                    text_parts.append(f"Topics: {', '.join(topics[:3])}")
                if quotes:
                    text_parts.append(f"Notable quote: {quotes[0][:200]}")
                
                paragraphs.append({
                    'title': node,
                    'paragraph_id': 0,
                    'text': ' '.join(text_parts),
                    'type': 'person'
                })
            
            elif node_type == 'quote':
                paragraphs.append({
                    'title': node_data.get('person', 'Unknown'),
                    'paragraph_id': int(node.split('_')[-1]) if '_quote_' in node else 0,
                    'text': node_data.get('text', ''),
                    'type': 'quote'
                })
            
            elif node_type == 'topic':
                # Get quotes about this topic
                incoming = list(self.graph.predecessors(node))
                if incoming:
                    paragraphs.append({
                        'title': node,
                        'paragraph_id': 0,
                        'text': f"Topic: {node}. Discussed by: {', '.join(incoming[:3])}",
                        'type': 'topic'
                    })
        
        return paragraphs
    
    def save_graph(self, filepath: str):
        """Save graph to file"""
        # Convert to JSON-serializable format
        graph_data = {
            'nodes': [
                {'id': n, **data} for n, data in self.graph.nodes(data=True)
            ],
            'edges': [
                {'source': u, 'target': v, **data} 
                for u, v, data in self.graph.edges(data=True)
            ]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)
    
    def load_graph(self, filepath: str) -> nx.MultiDiGraph:
        """Load graph from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            graph_data = json.load(f)
        
        G = nx.MultiDiGraph()
        for node in graph_data['nodes']:
            node_id = node.pop('id')
            G.add_node(node_id, **node)
        
        for edge in graph_data['edges']:
            source = edge.pop('source')
            target = edge.pop('target')
            G.add_edge(source, target, **edge)
        
        self.graph = G
        return G


class WikiQuoteKnowledgeGraph:
    """Wrapper to integrate WikiQuote with Hopfield network"""
    
    def __init__(self, scraper: WikiQuoteScraper):
        self.scraper = scraper
        self.paragraphs = []
        self.graph_data = None
    
    def build_from_scraped_data(self, people_names: List[str]) -> Dict:
        """Build knowledge graph and prepare for Hopfield encoding"""
        # Scrape data
        people_data = self.scraper.scrape_multiple_people(people_names)
        
        # Build graph
        graph = self.scraper.build_knowledge_graph(people_data)
        
        # Convert to paragraphs
        self.paragraphs = self.scraper.get_paragraphs_for_hopfield()
        
        return {
            'graph': graph,
            'paragraphs': self.paragraphs,
            'people_data': people_data
        }
    
    def get_paragraphs(self) -> List[Dict]:
        """Get paragraphs for Hopfield encoder"""
        return self.paragraphs
    
    def create_qa_pairs(self) -> List[Dict]:
        """Create question-answer pairs from quotes"""
        qa_pairs = []
        
        for person_data in self.scraper.quotes_data:
            person_name = person_data['name']
            quotes = person_data.get('quotes', [])
            
            # Who said this quote? (Generate more QA pairs)
            for quote in quotes[:20]:  # Increased to 20 quotes per person for more QA pairs
                if len(quote) > 20:  # Only use substantial quotes
                    qa_pairs.append({
                        'question': f'Who said "{quote[:100]}..."?',
                        'answer': person_name,
                        'context': [quote],
                        'type': 'author_identification'
                    })
            
            # What did X say? (Generate more variations)
            if quotes:
                # Generate multiple question variations for more QA pairs
                for quote in quotes[:15]:  # Increased for more QA pairs
                    if len(quote) > 20:
                        qa_pairs.append({
                            'question': f'What did {person_name} say about {quote[:50]}...?',
                            'answer': quote[:200],
                            'context': [quote],
                            'type': 'quote_retrieval'
                        })
                        
                        # Additional variation: quote completion
                        if len(quote) > 100:
                            qa_pairs.append({
                                'question': f'Complete the quote by {person_name}: "{quote[:80]}..."',
                                'answer': quote[80:200] if len(quote) > 200 else quote[80:],
                                'context': [quote],
                                'type': 'quote_completion'
                            })
        
        return qa_pairs

