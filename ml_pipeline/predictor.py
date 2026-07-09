import numpy as np

class MindScopePredictor:
    def __init__(self): self._loaded = False
    def load(self): self._loaded = True; print("[Predictor] Rule-based engine ready")
    def predict(self, inputs):
        dep = (
            (1 - (inputs.get("Sleep_Hours",7)-4)/6)*2.5 +
            inputs.get("Financial_Stress",5)/10*2.0 +
            inputs.get("Family_Pressure",5)/10*1.5 +
            (1-inputs.get("Family_Support_Score",5)/10)*1.2 +
            inputs.get("Social_Media_Usage",3)/8*0.8 +
            inputs.get("Academic_Pressure",5)/10*1.5 +
            (1-inputs.get("Social_Interaction_Score",5)/10)*0.8
        )
        dep = round(min(max(dep, 0.5), 9.5), 2)
        if dep>=7.0: risk,prob="Critical",round(min(75+dep*3,99),1)
        elif dep>=5.0: risk,prob="High",round(45+dep*4,1)
        elif dep>=3.0: risk,prob="Moderate",round(20+dep*5,1)
        else: risk,prob="Low",round(dep*6,1)
        return {"risk_level":risk,"probability":prob,"depression_est":dep}
