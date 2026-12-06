from scripts.night_detector_qc import pair_report


def test_missing_review_is_not_empty_ground_truth():
    assert pair_report({}, {}, set())["status"]=="no_common_reviewed_images"


def test_disagreement_uses_matched_box_denominator():
    doc=dict(images=[dict(id=1,file_name="N001.jpg",width=50,height=50)],
             categories=[dict(id=1,name="Car"),dict(id=2,name="Truck")],
             annotations=[dict(id=1,image_id=1,category_id=1,bbox=[0,0,10,10])])
    other=dict(doc,annotations=[dict(doc["annotations"][0],category_id=2),
                                dict(id=2,image_id=1,category_id=1,bbox=[30,30,10,10])])
    r=pair_report(doc,other,{"N001.jpg"})
    assert (r["only_left"],r["only_right"],r["wrong_class_rate"],r["mean_iou"])==(0,1,1.,1.)
