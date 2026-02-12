"""
Test script to verify WikiQuote scraping is working with real web requests
"""
from src.wikiquote_scraper import WikiQuoteScraper

def test_scraper():
    print("Testing WikiQuote Scraper with Real Web Requests")
    print("="*60)
    
    scraper = WikiQuoteScraper()
    
    # Test scraping Steve Jobs
    print("\nScraping Steve Jobs from WikiQuote...")
    result = scraper.scrape_person_page("Steve Jobs")
    
    print(f"\nResults:")
    print(f"  Name: {result['name']}")
    print(f"  URL: {result['url']}")
    print(f"  Quotes found: {len(result['quotes'])}")
    print(f"  Topics found: {len(result['topics'])}")
    print(f"  Related people: {len(result['related_people'])}")
    
    if result.get('error'):
        print(f"  ERROR: {result['error']}")
    else:
        print(f"\n  First 3 quotes:")
        for i, quote in enumerate(result['quotes'][:3], 1):
            print(f"    {i}. {quote[:100]}...")
        
        print(f"\n  Topics: {result['topics'][:5]}")
        print(f"\n  Related: {result['related_people'][:5]}")
    
    # Build knowledge graph
    print("\n" + "="*60)
    print("Building Knowledge Graph...")
    people_data = [result]
    graph = scraper.build_knowledge_graph(people_data)
    
    print(f"  Graph nodes: {len(graph.nodes())}")
    print(f"  Graph edges: {len(graph.edges())}")
    
    # Get paragraphs
    paragraphs = scraper.get_paragraphs_for_hopfield()
    print(f"  Paragraphs for Hopfield: {len(paragraphs)}")
    
    if paragraphs:
        print(f"\n  First paragraph:")
        print(f"    Title: {paragraphs[0]['title']}")
        print(f"    Text: {paragraphs[0]['text'][:150]}...")
    
    print("\n" + "="*60)
    print("Scraper test complete!")
    print("="*60)

if __name__ == "__main__":
    test_scraper()













