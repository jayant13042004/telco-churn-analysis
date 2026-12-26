from src.data import make_customer_data
from src.modeling import train_churn_models, score_customers, make_uplift_demo
from src.analysis import estimate_ltv, add_segments

def test_end_to_end_smoke():
    df=make_customer_data(700,7)
    result=train_churn_models(df)
    scored=score_customers(result,df)
    valued=estimate_ltv(scored)
    segmented=add_segments(valued)
    uplift=make_uplift_demo(segmented,7)
    assert scored.churn_probability.between(0,1).all()
    assert valued.estimated_ltv.ge(0).all()
    assert segmented.segment.notna().all()
    assert uplift.uplift.notna().all()
