import pandas as pd
from safedrive_v4.n3_ext.studio import select


def test_constraints_across_rounds_and_cost():
    pool = pd.DataFrame(dict(frame_id=list("abcde"), video_id=list("xxxyy"), t=[0,.5,2,0,2],
                             risk=[1,.9,.8,.7,.6], mi=[0]*5, proxy=[1]*5, context=list("ababb"), cost=[1]*5))
    selection = select(pool, "risk", 8, 1, ["a"], cap=2, cost_limit=2)
    assert selection.frame_id.tolist() == ["c","d"]
    assert select(pool, "context", 5, 1, pool.frame_id).empty


def test_reviewed_empty_is_distinct_from_unreviewed():
    from safedrive_v4.n3_ext.box_qc import compare_boxes
    import pytest
    doc = dict(images=[dict(id=1,file_name="a.jpg",width=50,height=50)],categories=[dict(id=1,name="car")],annotations=[])
    boxes = dict(doc, annotations=[dict(id=1,image_id=1,category_id=1,bbox=[0,0,20,20])])
    assert compare_boxes(doc,boxes,{"a.jpg"})[0]["unmatched_comparison"] == 1
    assert compare_boxes(boxes,boxes,{"a.jpg"})[0]["mean_matched_iou"] == 1.
    with pytest.raises(ValueError):
        compare_boxes(boxes,doc,set())


def test_adjudication_never_treats_disagreement_as_verified():
    from safedrive_v4.n3_ext.adjudication import adjudicate
    from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS
    a = {"t":{k:vals[0] for k,vals in ANSWER_FIELDS.items()}}
    b = {"t":dict(a["t"],difficulty="4")}
    result = adjudicate(a,b,{},"fixture",{"t","other"})
    assert result["accepted"] == {} and result["pending"] == ["t"]
    assert result["missing_two_reviews"] == ["other"]
    assert adjudicate(a,b,{"t":{"difficulty":"2"}},"fixture",{"t"})["accepted"]["t"]["difficulty"]=="2"


def test_cross_video_near_duplicates_do_not_relax_budget():
    pool = pd.DataFrame(dict(frame_id=list("abc"), video_id=list("xyz"), t=[0,0,0],risk=[1,.9,.8],
                             mi=[0]*3,proxy=[1]*3,context=["c"]*3,cost=[1]*3))
    vectors = pd.DataFrame([[1,0],[1,0],[0,1]],index=list("abc"))
    assert select(pool,"risk",3,71,visual_vectors=vectors).frame_id.tolist()==["a","c"]
    assert select(pool,"risk",2,71,["a"],visual_vectors=vectors).frame_id.tolist()==["c"]
