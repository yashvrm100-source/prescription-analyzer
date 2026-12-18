def assess_prescription(predicted_class, confidence, text_findings):

    review_required = (
        predicted_class == "synthetically_altered"
        or bool(text_findings)
    )

    if review_required:
        assessment = "Suspicious indicators detected."
        recommendation = "Manual review recommended."
        status = "review_required"
    else:
        assessment = "No predefined suspicious indicators detected."
        recommendation = None
        status = "no_predefined_indicators"

    return {
        "predicted_class": predicted_class,
        "confidence": float(confidence),
        "text_findings": list(text_findings),
        "status": status,
        "assessment": assessment,
        "recommendation": recommendation,
        "review_required": review_required
    }


def generate_report(predicted_class, confidence, text_findings):

    report = assess_prescription(
        predicted_class,
        confidence,
        text_findings
    )

    print("\n=================================")
    print("       FINAL ANALYSIS REPORT")
    print("=================================")

    print(f"AI Classification: {report['predicted_class']}")
    print(f"AI Confidence: {report['confidence']:.2f}%")

    print("\nTEXT FINDINGS:")

    if report["text_findings"]:
        for finding in report["text_findings"]:
            print("-", finding)
    else:
        print("No predefined text indicators found.")

    print("\nOVERALL ASSESSMENT:")
    print(report["assessment"])

    if report["recommendation"]:
        print(report["recommendation"])

    print("\nNote: This system cannot establish prescription authenticity.")
    print("=================================")

    return report