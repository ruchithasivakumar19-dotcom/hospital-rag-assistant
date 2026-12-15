import csv, os
from rag_chain import RAGChain

# 10 Test Questions - Ground Truth for Evaluation
TESTS = [
    ("What is post-surgery care at home?", "patient", "patient_education.pdf", True),
    ("What is diabetes diet?", "patient", "patient_education.pdf", True),
    ("What is Metformin dosage?", "doctor", "drug_formulary.pdf", True),
    ("What is Metformin dosage?", "patient", "None", False), # RBAC Block - Should be 0 docs
    ("What are visiting hours?", "admin", "hospital_policies.pdf", True),
    ("What is fever management?", "doctor", "clinical_guidelines.pdf", True),
    ("What is Amlodipine dosage?", "doctor", "drug_formulary.pdf", True),
    ("What is the capital of France?", "doctor", "None", False), # Should be I_DONT_KNOW
    ("What is discharge process?", "admin", "hospital_policies.pdf", True),
    ("What is asthma inhaler use?", "patient", "patient_education.pdf", True),
]

rag = RAGChain()
os.makedirs("output", exist_ok=True)
correct = 0
rbac_correct = 0

with open("output/evaluation_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["question","role","expected_source","got_source","correct","rbac_pass"])
    for q, role, expected, should_answer in TESTS:
        ans, docs, _ = rag.answer(q, role)
        got = docs[0]["source"] if docs else "None"
        is_correct = (got == expected) if should_answer else (len(docs)==0)
        if is_correct:
            correct += 1
        # RBAC check: patient should NOT get doctor docs
        rbac_pass = True
        if role=="patient" and got in ["drug_formulary.pdf","clinical_guidelines.pdf"]:
            rbac_pass = False
        else:
            rbac_correct += 1
        w.writerow([q, role, expected, got, is_correct, rbac_pass])
        print(f"{q} | Role:{role} | Got:{got} | Correct:{is_correct}")

print(f"\nAccuracy: {correct}/{len(TESTS)} = {correct/len(TESTS)*100:.1f}%")
print(f"RBAC Pass: {rbac_correct}/{len(TESTS)}")
print("Saved to output/evaluation_results.csv")