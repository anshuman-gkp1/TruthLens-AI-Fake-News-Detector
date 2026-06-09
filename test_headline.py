import asyncio, sys
sys.path.insert(0, 'd:/RESUME_PROJECT/fake-news-detector')
from backend.app.services.demo_predictor import run_demo_prediction

async def test():
    headline = "Indian diaspora groups welcome court ruling striking down $100,000 H-1B visa fee"
    url = "https://www.thehindu.com/news/national/indian-diaspora-groups-welcome-court-ruling-striking-down-100000-h-1b-visa-fee/article71079145.ece"
    
    fake_headline = "BREAKING!! Government HIDING 5G Cancer TRUTH from you!!"
    
    r = await run_demo_prediction(headline, url)
    f = await run_demo_prediction(fake_headline)
    
    rs = r["final_score"]
    rv = r["final_verdict"]
    rc = r["final_confidence"]
    src = r["source"]
    
    fs2 = f["final_score"]
    fv2 = f["final_verdict"]
    fc2 = f["final_confidence"]

    print("=== The Hindu HEADLINE + URL ===")
    print(f"  text_score : {r['scores']['ml_score']}")
    print(f"  source     : {src['domain']} ({src['score']*100:.0f}%) — {src['verdict']}")
    print(f"  fact_check : {r['scores']['fact_check_score']}")
    print(f"  FINAL      : {rs} ({rv}) | confidence: {rc*100:.0f}%")
    print()
    print("=== FAKE HEADLINE (no URL) ===")
    print(f"  FINAL      : {fs2} ({fv2}) | confidence: {fc2*100:.0f}%")

asyncio.run(test())
