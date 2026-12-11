from pathlib import Path
from owlready2 import (
    Thing,
    ObjectProperty,
    DataProperty,
    FunctionalProperty,
    get_ontology,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ONTOLOGY_DIR = BASE_DIR / "ontology"
ONTOLOGY_PATH = ONTOLOGY_DIR / "student_support.owl"
ONTOLOGY_IRI = "http://example.org/ontologies/undergraduate_student_support.owl"


def build_student_support_ontology(output_path: Path = ONTOLOGY_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onto = get_ontology(ONTOLOGY_IRI)

    with onto:
        # 1. Core Classes
        class StudentConcern(Thing):
            pass

        class AcademicConcern(StudentConcern):
            pass

        class WellbeingConcern(StudentConcern):
            pass

        class SupportResource(Thing):
            pass

        class GuidanceDocument(SupportResource):
            pass

        class ReferralService(SupportResource):
            pass

        # 2. Relationships (Object Properties)
        class hasConcern(ObjectProperty):
            domain = [Thing]
            range = [StudentConcern]

        class supportedBy(ObjectProperty):
            domain = [StudentConcern]
            range = [SupportResource]

        class recommendsResource(ObjectProperty):
            domain = [StudentConcern]
            range = [SupportResource]

        class requiresReferral(ObjectProperty):
            domain = [StudentConcern]
            range = [ReferralService]

        # 3. Properties (Data Properties)
        class resource_title(DataProperty, FunctionalProperty):
            domain = [SupportResource]
            range = [str]

        class description(DataProperty, FunctionalProperty):
            domain = [Thing]
            range = [str]

        class source(DataProperty, FunctionalProperty):
            domain = [SupportResource]
            range = [str]

        class applicable_concern(DataProperty):
            domain = [SupportResource]
            range = [str]

        class eligibility_or_applicability(DataProperty, FunctionalProperty):
            domain = [SupportResource]
            range = [str]

        # 4. Sample Instances — Concerns
        study_planning_issue = AcademicConcern(
            "StudyPlanningDifficulty",
            description="Difficulty organizing coursework, lecture catch-up, or weekly study schedules.",
        )
        exam_stress_issue = AcademicConcern(
            "ExamStressAndTimePressure",
            description="Heightened examination anxiety, revision overload, or poor exam time management.",
        )
        adjustment_issue = WellbeingConcern(
            "UniversityAdjustmentDifficulty",
            description="Challenges adapting to university life, homesickness, or early burnout.",
        )
        high_risk_distress = WellbeingConcern(
            "AcuteDistressOrCrisisConcern",
            description="Severe emotional distress or sensitive disclosure requiring qualified human intervention.",
        )

        # 5. Sample Instances — Guidance Documents
        academic_guide = GuidanceDocument(
            "AcademicStudyPlanningGuide",
            resource_title="Academic Difficulties and Study Planning Guide",
            description="Strategies for task breakdown, weekly study blocks, active recall, and academic advising.",
            source="data/kb_docs/01_academic_study_planning.md",
            applicable_concern=["StudyPlanningDifficulty"],
            eligibility_or_applicability="All undergraduate students seeking study-planning guidance.",
        )
        exam_guide = GuidanceDocument(
            "ExamStressTimeManagementGuide",
            resource_title="Examination Stress and Time Management Guide",
            description="Revision prioritization, focused study intervals, exam practice, and stress management.",
            source="data/kb_docs/02_exam_stress_time_management.md",
            applicable_concern=["ExamStressAndTimePressure"],
            eligibility_or_applicability="Undergraduate students preparing for exams or managing exam stress.",
        )
        wellbeing_guide = GuidanceDocument(
            "AdjustmentWellbeingGuide",
            resource_title="University Adjustment and General Student Wellbeing Guide",
            description="Guidance on university transition, daily routines, peer connection, and early burnout.",
            source="data/kb_docs/03_adjustment_student_wellbeing.md",
            applicable_concern=["UniversityAdjustmentDifficulty"],
            eligibility_or_applicability="Undergraduate students adjusting to university or managing everyday wellbeing.",
        )
        support_directory = GuidanceDocument(
            "SupportServicesDirectoryGuide",
            resource_title="University Counselling, Academic Advising, and Support Services",
            description="Overview of academic advising, counselling services, and when to seek human support.",
            source="data/kb_docs/04_counselling_advising_support.md",
            applicable_concern=[
                "StudyPlanningDifficulty",
                "ExamStressAndTimeManagementGuide",
                "UniversityAdjustmentDifficulty",
                "AcuteDistressOrCrisisConcern",
            ],
            eligibility_or_applicability="Undergraduate students looking for institutional support pathways.",
        )

        # 6. Sample Instances — Referral Services
        academic_advising = ReferralService(
            "AcademicAdvisingService",
            resource_title="University Academic Advising",
            description="Advising on study plans, course/module load, academic progression, and faculty support.",
            source="data/kb_docs/04_counselling_advising_support.md",
            applicable_concern=["StudyPlanningDifficulty"],
            eligibility_or_applicability="Undergraduate students facing academic planning or progression concerns.",
        )
        counselling_service = ReferralService(
            "UniversityCounsellingService",
            resource_title="University Counselling and Wellbeing Services",
            description="Confidential emotional and wellbeing support for students experiencing stress or adjustment issues.",
            source="data/kb_docs/04_counselling_advising_support.md",
            applicable_concern=["ExamStressAndTimeManagementGuide", "UniversityAdjustmentDifficulty"],
            eligibility_or_applicability="Enrolled undergraduate students seeking emotional or wellbeing support.",
        )
        urgent_human_support = ReferralService(
            "QualifiedCounsellorOrCrisisReferral",
            resource_title="Qualified Counsellor / Urgent Support Referral",
            description="Immediate human professional or crisis/emergency support pathway for sensitive or high-risk disclosures.",
            source="data/kb_docs/04_counselling_advising_support.md",
            applicable_concern=["AcuteDistressOrCrisisConcern"],
            eligibility_or_applicability="Any student experiencing acute distress, crisis, or requiring qualified clinical help.",
        )

        # 7. Link Concerns to Resources and Referrals
        study_planning_issue.recommendsResource = [academic_guide, support_directory]
        study_planning_issue.supportedBy = [academic_guide]
        study_planning_issue.requiresReferral = [academic_advising]

        exam_stress_issue.recommendsResource = [exam_guide, support_directory]
        exam_stress_issue.supportedBy = [exam_guide]
        exam_stress_issue.requiresReferral = [counselling_service]

        adjustment_issue.recommendsResource = [wellbeing_guide, support_directory]
        adjustment_issue.supportedBy = [wellbeing_guide]
        adjustment_issue.requiresReferral = [counselling_service]

        high_risk_distress.recommendsResource = [support_directory]
        high_risk_distress.supportedBy = [support_directory]
        high_risk_distress.requiresReferral = [urgent_human_support, counselling_service]

    onto.save(file=str(output_path), format="rdfxml")
    print(f"Ontology saved to: {output_path}")
    print(f"Classes ({len(list(onto.classes()))}): {[c.name for c in onto.classes()]}")
    print(f"Object properties: {[p.name for p in onto.object_properties()]}")
    print(f"Individuals ({len(list(onto.individuals()))}): {[i.name for i in onto.individuals()]}")
    return onto


if __name__ == "__main__":
    build_student_support_ontology()