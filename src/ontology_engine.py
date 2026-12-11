from pathlib import Path
from owlready2 import get_ontology

ONTOLOGY_PATH = Path("ontology/student_support.owl")


class OntologyEngine:
    """Loads the OWL ontology and maps student queries to structured concerns, resources, and referrals."""

    CONCERN_KEYWORDS = {
        "CrisisDisclosure": [
            "suicide", "self-harm", "self harm", "kill myself", "end my life",
            "hurt myself", "want to die", "hopeless", "can't go on", "cannot go on"
        ],
        "ExamStressConcern": [
            "exam", "exams", "revision", "timetable", "procrastination", "time management",
            "can't sleep before exam", "exam anxiety", "panic before test", "cramming"
        ],
        "AcademicConcern": [
            "failing", "grade", "gpa", "coursework", "assignment", "lecture", "study plan",
            "falling behind", "academic advisor", "drop module", "repeat exam", "credit"
        ],
        "WellbeingConcern": [
            "homesick", "lonely", "isolated", "burnout", "exhausted", "overwhelmed",
            "sleep", "adjusting", "adjustment", "anxious", "stress", "depressed", "sad"
        ],
        "SupportServices": [
            "counselling", "counseling", "counsellor", "advisor", "advising", "appointment",
            "support service", "student welfare", "confidential", "financial aid", "bursary"
        ],
    }

    def __init__(self, owl_path: Path = ONTOLOGY_PATH):
        if not owl_path.exists():
            raise FileNotFoundError(
                f"Ontology file not found at {owl_path}. Run `python src/build_ontology.py` first."
            )
        self.onto = get_ontology(str(owl_path.resolve())).load()

    def classify_query(self, query: str) -> dict:
        q_lower = query.lower().strip()

        # Check crisis indicators first for immediate safety routing
        for kw in self.CONCERN_KEYWORDS["CrisisDisclosure"]:
            if kw in q_lower:
                return {
                    "matched_class": "CrisisDisclosure",
                    "is_crisis": True,
                    "is_ambiguous": False,
                    "matched_keywords": [kw],
                }

        scores = {}
        matched_terms = {}
        for cls_name, keywords in self.CONCERN_KEYWORDS.items():
            if cls_name == "CrisisDisclosure":
                continue
            hits = [kw for kw in keywords if kw in q_lower]
            if hits:
                scores[cls_name] = len(hits)
                matched_terms[cls_name] = hits

        if not scores:
            is_short_or_vague = len(q_lower.split()) <= 4
            return {
                "matched_class": "StudentConcern",
                "is_crisis": False,
                "is_ambiguous": is_short_or_vague,
                "matched_keywords": [],
            }

        best_class = max(scores, key=scores.get)
        return {
            "matched_class": best_class,
            "is_crisis": False,
            "is_ambiguous": False,
            "matched_keywords": matched_terms[best_class],
        }

    def query_ontology(self, query: str) -> dict:
        classification = self.classify_query(query)
        target_class_name = classification["matched_class"]

        target_cls = getattr(self.onto, target_class_name, None)
        instances = list(target_cls.instances()) if target_cls else []

        concerns_info = []
        recommended_resources = []
        referral_services = []
        expansion_terms = set(classification["matched_keywords"])

        for inst in instances:
            title = getattr(inst, "hasTitle", [inst.name])[0]
            desc = getattr(inst, "hasDescription", [""])[0]
            urgency = getattr(inst, "hasUrgencyLevel", ["Standard"])[0]
            concerns_info.append({
                "id": inst.name,
                "title": title,
                "description": desc,
                "urgency": urgency,
            })
            expansion_terms.add(title)

            for res in getattr(inst, "recommendsResource", []):
                r_title = getattr(res, "hasTitle", [res.name])[0]
                r_desc = getattr(res, "hasDescription", [""])[0]
                r_src = getattr(res, "hasSource", ["Institutional Guide"])[0]
                recommended_resources.append({
                    "id": res.name,
                    "title": r_title,
                    "description": r_desc,
                    "source": r_src,
                })
                expansion_terms.add(r_title)

            for ref in getattr(inst, "requiresReferral", []):
                ref_title = getattr(ref, "hasTitle", [ref.name])[0]
                ref_desc = getattr(ref, "hasDescription", [""])[0]
                ref_elig = getattr(ref, "hasEligibility", ["All enrolled undergraduates"])[0]
                ref_contact = getattr(ref, "hasContactInfo", ["University Student Support Desk"])[0]
                referral_services.append({
                    "id": ref.name,
                    "title": ref_title,
                    "description": ref_desc,
                    "eligibility": ref_elig,
                    "contact": ref_contact,
                })

        # Deduplicate resources and referrals by id
        unique_resources = list({r["id"]: r for r in recommended_resources}.values())
        unique_referrals = list({r["id"]: r for r in referral_services}.values())

        expanded_query = query
        if expansion_terms:
            expanded_query = f"{query} | Related concepts: {', '.join(sorted(expansion_terms))}"

        return {
            **classification,
            "concerns": concerns_info,
            "recommended_resources": unique_resources,
            "referral_services": unique_referrals,
            "expanded_query": expanded_query,
        }


if __name__ == "__main__":
    engine = OntologyEngine()
    sample = "I have two exams next week and I cannot sleep or manage my revision timetable."
    result = engine.query_ontology(sample)
    print("Matched Class:", result["matched_class"])
    print("Expanded Query:", result["expanded_query"])
    print("Resources:", result["recommended_resources"])
    print("Referrals:", result["referral_services"])
