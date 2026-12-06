# STTHK 3013 (Pattern Recognition and Analysis)

![UUM logo](images/project/uum-logo.png)

**A261 – Group Final Project (20%)**
Instructor: Mohamad Raziff Ramli, PhD
Submission date: To be announced via UUM Learning Portal

> Source: `STTHK3013_Final_Project_20.pdf` (4 pages). Page renders are in [`images/project/`](images/project/) (`page-1.png` … `page-4.png`) in case the layout matters.

## Project Objective

This group project aims to evaluate the performance of selected pattern recognition techniques using real-world data. Students will implement a suitable technique, develop an interactive Gradio interface, and critically interpret quantitative findings in a journal-style research report.

## Learning Outcomes

By completing this project, students will be able to:

1. Select and justify suitable pattern recognition techniques for a real-world application.
2. Prepare and process datasets relevant to the selected project.
3. Develop a working Python-based pattern recognition system with a Gradio user interface.
4. Evaluate and compare model performance using appropriate quantitative metrics.
5. Critically discuss experimental results, limitations, and performance trade-offs.
6. Communicate research findings in a structured journal-style report.

## General Instruction

- Students must work in groups of a maximum of **FOUR (4)** members and select **ONE (1)** approved project title.
- Students may use any suitable YOLO version or another relevant pattern recognition technique; the choice must be justified.
- Use a suitable real-world dataset and document its source, preprocessing, and evaluation split.
- All implementations must use Python and include a functional Gradio graphical user interface (GUI).
- The GUI must accept appropriate input (e.g., images or videos), run recognition, and display prediction results.
- Include experimental outputs (tables, graphs, and examples) and explanations in the report.
- The primary assessment is CLO3 (C5 – Evaluate), not the complexity of the interface.

## Proposed Final Project Titles (Select ONE)

Each group must select one title from the following list. The selected YOLO version or other suitable technique may be justified according to the project requirements.

1. Deep Learning-Based Object Detection for Urban Traffic Surveillance
2. Lightweight YOLO-Based Small Object Detection for Motorcycle Recognition in Urban Traffic
3. Image Enhancement and YOLO-Based Object Detection for Nighttime Parking Surveillance
4. Multi-Object Tracking Using YOLO and DeepSORT for Pedestrian Monitoring in Shopping Complexes
5. Human Pose Estimation and Geometric Feature Analysis for Sitting Posture Classification Among University Students
6. YOLO-Based Object Detection and Tracking for Classroom Occupancy Estimation
7. Transfer Learning-Based Vehicle Detection for University Campus Traffic Monitoring
8. Object Detection and Instance Segmentation for Automated Recyclable Waste Classification
9. Privacy-Preserving Object Detection Using YOLO and Image Anonymization for Public Space Surveillance
10. YOLO-Based Spatial and Spatiotemporal Pattern Analysis for Pedestrian–Vehicle Conflict Detection at University Crossings
11. Lightweight Deep Learning-Based Object Detection for Motorcycle Recognition on Edge Devices
12. YOLO and Multi-Object Tracking for Automated Vehicle Counting in University Parking Facilities
13. Feature Extraction and Machine Learning Classification for Automated Fruit Quality Grading
14. Human Pose Estimation and Machine Learning Classification for Home Exercise Recognition
15. Multi-Task Deep Learning-Based Visual Pattern Recognition for Human Activity Monitoring in Public Parks

## Part A – Technique Selection and Dataset Preparation

1. **Pattern Recognition Technique Selection** – Select a suitable technique for the chosen real-world case study. Explain and justify its suitability.
2. **Dataset Preparation** – Obtain and describe the dataset. Perform necessary preprocessing, annotation, and preparation.

## Part B – System Development and Gradio Interface

1. **Pattern Recognition Implementation** – Implement the selected technique using Python.
2. **Gradio Interface Development** – Create an interactive GUI that supports data input, model inference, and visualized predictions. Include relevant outputs such as confidence scores, object counts, or summary tables where applicable.

## Part C – Performance Evaluation (CLO3 – C5)

1. **Quantitative Performance Evaluation** – Evaluate the technique using suitable metrics and compare at least two techniques or experimental configurations.
2. **Results and Critical Discussion** – Present results using tables or plots. Interpret differences, limitations, and trade-offs, and justify conclusions using experimental evidence.

## Part D – Research Report and Demonstration

1. **Journal-Style Research Report** – Include Abstract, Introduction, Literature Review, Research Methodology, Experimental Results and Discussion, Conclusion, and References (IEEE format).
2. **Project Demonstration** – Demonstrate the Gradio application and explain the workflow and experimental findings.

## Expected Deliverables

1. Python source code and functional Gradio application.
2. Dataset description and experimental results.
3. Final journal-style research report.
4. Project presentation and system demonstration.

## Assessment Rubrics and Mark Allocation

> **Important:** A functional Gradio application alone is insufficient. CLO3 (C5) requires quantitative evaluation, justified comparisons and critical interpretation of performance on real-world data.

### Assessment Structure

The project contributes 20% to the course assessment: the implementation and journal-style research report are assessed out of 100 marks and weighted at 15%; the presentation and live demonstration are assessed separately out of 100 marks [sic – the table below gives 20 marks] and weighted at 5%. Both assess CLO3 (C5 – Evaluate).

| Component | Raw marks | Course weight |
|---|---|---|
| Project implementation and research report | 100 | 15% |
| Presentation and demonstration | 20 | 5% |
| **TOTAL** | 100-mark project rubric + 20-mark presentation rubric | 20% |

### Rubric A – Project Implementation and Research Report (100 Marks; 15%)

| Criterion | Marks | Performance descriptors |
|---|---|---|
| Research problem, objectives and case-study relevance | 10 | 9–10: Precise, measurable objectives; strong case-study justification. 7–8: Clear problem and objectives with minor gaps. 5–6: Broad objectives or limited justification. 0–4: Unclear or poorly aligned problem. |
| Critical literature review and technique justification | 10 | 9–10: Critically compares relevant studies, identifies a defensible gap, justifies method. 7–8: Good comparison and justification. 5–6: Mostly descriptive review. 0–4: Weak sources or unsupported method selection. |
| Dataset preparation and experimental design | 15 | 13–15: Reproducible data source, labels, splits, leakage controls, fair baselines and controlled variables. 10–12: Sound design with minor omissions. 7–9: Partial controls or limited documentation. 0–6: Unreliable design or insufficient data documentation. |
| Pattern recognition implementation and Gradio interface | 15 | 13–15: Working reproducible pipeline and functional Gradio input, inference, prediction display and error handling. 10–12: Functional with minor issues. 7–9: Partly functional or limited outputs. 0–6: Major implementation or UI failures. |
| Quantitative performance evaluation and comparison | 25 | 22–25: Appropriate metrics, fair comparison of at least two techniques/configurations, clear tables/plots, strong evidence. 17–21: Sound evaluation with minor gaps. 12–16: Limited metrics or weak comparisons. 0–11: Inadequate or incorrect evaluation. |
| Critical interpretation, limitations and conclusions | 15 | 13–15: Evidence-based explanation of trade-offs, error patterns, limitations and justified conclusions. 10–12: Good interpretation with minor gaps. 7–9: Mostly descriptive discussion. 0–6: Unsupported conclusions or little critical evaluation. |
| Journal-style report quality and reproducibility | 10 | 9–10: Complete scholarly structure, coherent writing, IEEE citations, clear figures and reproducible settings. 7–8: Well organized with minor issues. 5–6: Several omissions. 0–4: Poorly structured or insufficient reporting. |
| **TOTAL** | **100** | |

### Rubric B – Presentation and Gradio Demonstration (20 Marks; 5%)

| Criterion | Marks | Performance descriptors |
|---|---|---|
| Research problem, objectives and methodology | 3 | 3: Clear problem, measurable objectives and justified methodology; 2: Mostly clear with minor gaps; 1: Limited justification; 0: Missing or incorrect. |
| Experimental results and performance evaluation | 6 | 5–6: Accurate quantitative results, appropriate metrics, fair comparisons and clear interpretation; 3–4: Adequate results with some gaps; 1–2: Limited or weak comparison; 0: No meaningful results. |
| Critical discussion and justification of findings | 4 | 4: Evidence-based evaluation of trade-offs, errors, limitations and conclusions; 3: Good discussion with minor omissions; 1–2: Mostly descriptive or weakly supported; 0: Absent. |
| Gradio interface and live demonstration | 4 | 4: Fully functional input, inference and clear output demonstration; 3: Functional with minor issues; 1–2: Partial functionality or incomplete demonstration; 0: No working demonstration. |
| Presentation clarity and response to questions | 3 | 3: Clear, organized presentation and accurate evidence-based answers with group participation; 2: Generally clear, minor gaps; 1: Unclear or weak answers; 0: Not demonstrated. |
| **TOTAL** | **20** | |

### Mark Conversion

Project contribution = (Rubric A score ÷ 100) × 15%. Presentation contribution = (Rubric B score ÷ 20) × 5%. Combined course contribution = the sum of both components (maximum 20%).

**Example:** 80/100 for the project and 18/20 for the presentation gives 12% + 4.5% = 16.5% out of 20%.

> **Assessment note:** Marks should reward justified evaluation of techniques and evidence-based conclusions (CLO3, C5). Gradio is compulsory as the demonstration interface, but interface appearance should not outweigh research performance evaluation.
