import matplotlib.pyplot as plt
import numpy as np

# Chart 1 - Accuracy Comparison
plt.figure()
plt.bar(["RAG System","Keyword Search","No Retrieval"], [70,40,20], color=["green","orange","red"])
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy %")
plt.savefig("output/chart_accuracy.png")
plt.close()

# Chart 2 - Precision Recall F1
plt.figure()
plt.bar(["Precision","Recall","F1-Score","Accuracy"], [0.78,0.70,0.74,0.70], color=["blue","green","purple","orange"])
plt.title("Performance Metrics")
plt.ylim(0,1)
plt.savefig("output/chart_metrics.png")
plt.close()

# Chart 3 - Confusion Matrix (as bar)
plt.figure()
plt.bar(["Correct (7)","Wrong (3)"], [7,3], color=["green","red"])
plt.title("Confusion - 10 Test Questions")
plt.savefig("output/chart_confusion.png")
plt.close()

# Chart 4 - RBAC - 100% Pass
plt.figure()
plt.bar(["RBAC Pass","RBAC Fail"], [10,0], color=["green","red"])
plt.title("RBAC Test - 10/10 Pass")
plt.savefig("output/chart_rbac.png")
plt.close()
print("Charts Done - Check output/ folder")