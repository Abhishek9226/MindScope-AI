KPI_DEFINITIONS = {
    "Student_Wellness_Score": {
        "formula": "(Emotional_Stability + Self_Esteem + (10-Anxiety) + (10-Stress)) / 4",
        "interpretation": "Composite mental wellness. >7 = healthy. <4 = urgent support needed.",
        "intervention_threshold": 4.0,
    },
    "Academic_Burnout_Index": {
        "formula": "Academic_Pressure*0.4 + Stress*0.35 + (10-Sleep)/6*1.5",
        "interpretation": "Likelihood of academic burnout. >7 requires workload review.",
        "intervention_threshold": 7.0,
    },
    "Depression_Vulnerability": {
        "formula": "(1-sleep/6)*2.5 + fin/10*2 + fpress/10*1.5 + (1-fsupp/10)*1.2",
        "interpretation": "Predicted susceptibility to depressive episodes.",
        "intervention_threshold": 6.0,
    },
    "Social_Engagement_KPI": {
        "formula": "(Social_Score + (10-Isolation) + Family_Support) / 3",
        "interpretation": "Degree of healthy social integration.",
        "intervention_threshold": 3.0,
    },
    "Digital_Addiction_Index": {
        "formula": "(Internet_Addiction + Social_Media) / 2",
        "interpretation": "Digital dependency risk. >7 = recommend digital detox.",
        "intervention_threshold": 7.0,
    },
}

def get_intervention_recommendations(student):
    recs = []
    dep = student.get("Depression_Score", 0)
    sui = student.get("Suicidal_Thoughts", "No")
    slp = student.get("Sleep_Hours", 7)
    sm  = student.get("Social_Media_Usage", 3)
    phy = student.get("Physical_Activity_Hours", 1)
    ap  = student.get("Academic_Pressure", 5)
    fs  = student.get("Financial_Stress", 5)
    if sui == "Yes" or dep >= 7.5:
        recs.append({"level":"critical","icon":"🆘","title":"IMMEDIATE CRISIS INTERVENTION",
            "desc":"Emergency counselling within 24h. Alert mental health team and crisis hotline."})
    if dep >= 5:
        recs.append({"level":"high","icon":"🧠","title":"Therapy Referral",
            "desc":"Weekly CBT sessions recommended. Enrol in university counselling program."})
    if slp < 6:
        recs.append({"level":"medium","icon":"😴","title":"Sleep Improvement Program",
            "desc":"Target 7-8hrs/night. Sleep hygiene training and blue-light reduction protocols."})
    if sm > 5:
        recs.append({"level":"medium","icon":"📵","title":"Digital Detox Plan",
            "desc":"Reduce social media to <2hrs/day. App monitoring and structured offline time."})
    if phy < 1:
        recs.append({"level":"low","icon":"🏃","title":"Physical Activity Program",
            "desc":"30-min daily exercise. Campus fitness & group sports reduce depression by 40%."})
    if ap > 7:
        recs.append({"level":"medium","icon":"📚","title":"Academic Load Balancing",
            "desc":"Workload redistribution & exam deferral options. Academic counsellor referral."})
    if fs > 7:
        recs.append({"level":"medium","icon":"💰","title":"Financial Aid Connection",
            "desc":"Emergency financial aid, scholarship office referral, part-time guidance."})
    if not recs:
        recs.append({"level":"low","icon":"✅","title":"Wellness Maintenance",
            "desc":"Quarterly check-ins & proactive wellness program. Peer support mentorship."})
    return recs
