import dspy

# acid rock drainage 

class AcidRock(dspy.Signature):
    """
    Given a piece of technical text, detect whether it discusses
    acid rock drainage (ARD) mitigation and extract key details.
    """
    text: str = dspy.InputField(
        desc="Raw text from a scientific article, report, or conference paper."
    )

    presence: bool = dspy.OutputField(
        desc="True if the text discusses any ARD reduction or mitigation methods; False otherwise."
    )
    methods: str = dspy.OutputField(
        desc="Comma-separated list of ARD mitigation methods explicitly mentioned (e.g., 'lime addition, wetland treatment'). Empty if none."
    )
    contaminants: str = dspy.OutputField(
        desc="Comma-separated list of contaminants related to ARD mentioned in the text (e.g., 'Fe, Cu, Zn, sulfate'). Empty if none."
    )
    effectiveness: str = dspy.OutputField(
        desc="Any statement about effectiveness (e.g., % removal, concentration reduction, or qualitative assessments). Empty if none."
    )
    confidence: float = dspy.OutputField(
        desc="Model's confidence score in [0, 1]."
    )
    reasoning: str = dspy.OutputField(
        desc="One short sentence explaining why these outputs were chosen."
    )

class AcidRockExtractor:
    """
    Helper to run the AcidRock DSPy program on a text chunk.
    """

    def __init__(self):
        # Each call to this class will reuse the globally-configured LM in dspy.configure()
        self.program = dspy.Predict(AcidRock)

    def analyze(self, text: str):
        """
        Run ARD analysis on a given text.

        Returns:
            (presence, methods, contaminants, effectiveness, confidence, reasoning)
        """
        result = self.program(text=text)
        return (
            result.presence,
            result.methods,
            result.contaminants,
            result.effectiveness,
            result.confidence,
            result.reasoning,
        )





# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")
#     pdf_name: str = dspy.InputField(desc="PDF filename (no path).")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
#         "Goal: Extract up to 10 candidate contaminant mentions discussed as a concern.\n"
#         "It's OK to be over-inclusive, BUT 'evidence' MUST be a verbatim quote from the input text.\n\n"

#         "Contaminant can be a chemical/element/compound OR named water-quality parameter "
#         "(e.g., dissolved copper, total iron, molybdenum, sulphate, pH, dissolved oxygen).\n\n"

#         "Schema (exact keys):\n"
#         "[{\"contaminant\":\"<string>\","
#         "\"concern_type\":\"<exceedance|risk|trend|regulatory|treatment|other>\","
#         "\"evidence\":\"<ONE continuous verbatim quote copied exactly from input; <=25 words>\","
#         "\"context\":\"<short paraphrase <=30 words>\"}]\n\n"

#         "Rules:\n"
#         "- evidence MUST be copied exactly from the input text (character-for-character, including capitalization/punctuation).\n"
#         "- evidence must be ONE continuous span (no stitching).\n"
#         "- concern_type MUST be one of: exceedance|risk|trend|regulatory|treatment|other.\n"
#         "- If none, return []."
#     ))

# from old script, and added confidence
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF.")
#     pdf_name: str = dspy.InputField(desc="PDF filename (no path).")

#     mentions_json: str = dspy.OutputField(
#         desc=(
#         "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
#         "A 'concern' mention must include at least one of: "
#         "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
#         "(b) explicit risk/impact/threat wording, "
#         "(c) explicit 'contaminant of concern' or similar wording, "
#         "(d) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
#         "(e) explicit mention of methods used to mitigate of treat the contaminant. "
#         "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
#         "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
#         "Schema (exact keys): "
#             "[{"
#             "\"contaminant\":\"<string>\","
#             "\"concern_type\":\"<exceedance|risk|trend|regulatory|other>\","
#             "\"evidence\":\"<ONE full sentence copied verbatim from the text that supports why it is a concern>\","
#             "\"context\":\"<1 short sentence paraphrase>\","
#             "\"confidence\":<float 0 to 1>"
#             "}]. "
#             "If none, return []."
#             )
#     )

# exact copy from old script
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF.")
#     pdf_name: str = dspy.InputField(desc="PDF filename (no path).")

#     mentions_json: str = dspy.OutputField(
#         desc=(
#         "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
#         "A 'concern' mention must include at least one of: "
#         "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
#         "(b) explicit risk/impact/threat wording, "
#         "(c) explicit 'contaminant of concern' or similar wording, "
#         "(d) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
#         "(e) explicit mention of methods used to mitigate of treat the contaminant. "
#         "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
#         "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
#         "Schema (exact keys): "
#             "[{"
#             "\"contaminant\":\"<string>\","
#             "\"concern_type\":\"<exceedance|risk|trend|regulatory|other>\","
#             "\"evidence\":\"<short quote from the text>\","
#             "\"context\":\"<1 short sentence paraphrase>\""
#             "}]. "
#             "If none, return []."
#             )
#     )

# # copy from old script, edited on 1/23/2026 after running with Qwen for the first time
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF.")

#     mentions_json: str = dspy.OutputField(
#         desc=(
#         "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
#         "A 'concern' mention must include at least one of: "
#         "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
#         "(b) explicit risk/impact/threat wording, "
#         "(c) explicit 'contaminant of concern' or similar wording, "
#         "(d) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
#         "(e) explicit mention of methods used to mitigate of treat the contaminant. "
#         "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
#         "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
#         "Schema (exact keys):\n"
#         "[{"
#         "\"contaminant\":\"<string>\","
#         "\"concern_type\":\"<exceedance of guideline or regulatory limit|elevated levels|increasing trend|decreasing trend|abnormality|known source or pathway|other>\","
#         "\"evidence\":\"<ONE continuous full sentence copied verbatim from the text>\","
#         "\"context\":\"<ONE short sentence paraphrase explaining the reasoning>\","
#         "\"limit_exceeded\":\"<If concern_type is exceedance, list the limit(s) exceeded (e.g., BC wildlife WQG). Otherwise use empty string>\","
#         "\"confidence\":\"<float between 0 and 1>\""
#         "}].\n"
#         "If none, return []."
#             )
#     )

# copy from old script, edited on 1/26/2026 after running with Qwen for the first time - draft below
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF.")
#     pdf_name: str = dspy.InputField(desc="PDF filename (no path).")

#     mentions_json: str = dspy.OutputField(
#         desc=(
#         "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
#         "A 'concern' mention must include at least one of: "
#         "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
#         "(b) explicit risk/impact/threat wording, "
#         "(c) explicit 'contaminant of concern' or similar wording, "
#         "(d) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
#         "(e) explicit mention of methods used to mitigate of treat the contaminant, "
#         "(f) an explicit mention of increasing or decreasing trend,"
#         "(g) an explicit mention of pathways producing this contaminant"
#         "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
#         "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
#         "Schema (exact keys): "
#             "[{"
#             "\"contaminant\":\"<string>\"," including "total" or "dissolved" is ok, but make sure to fully spell out the contaminant (e.g., "iron", not "Fe")
#             "\"concern_type\":\"<exceedance|elevated levels|increasing trend|other>\"," "increasing or decreasing trends should be about temporal trends, not spatial patterns". do not include model comparisons. do not include procedures descriptions. pick elevated levels if appraoching but not exceeding a limit or guideline.
#             "\"evidence\":\"<full sentence verbatim from the text>\","
#             "\"context\":\"<1 short sentence paraphrase, with the reasoning>\","
#             "\limit_exceeded\": is concern_type is exceedance, list limits that are exceeded. e.g., BC wildlife WQG"
#             "}]. "
#             "If none, return []."
#             )
#     )

# used for 2_2026_01_28_results.csv
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"

#         "Goal: Extract up to 10 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/above guideline/standard/limit/permit; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference.\n"
#         "(c) Risk/impact/threat language tied to the contaminant.\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
#         "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, "
#         "DL not meeting permit requirements, realized DL >= guideline).\n\n"

#         "IGNORE purely descriptive monitoring/measurement listings, analyte lists, tables of values, and figure captions "
#         "UNLESS they explicitly state concern (e.g., 'exceeds guideline', 'elevated relative to baseline', "
#         "'risk to aquatic life', 'increasing trend', 'leaching produces X', 'DL did not meet permit requirement').\n\n"

#         "Contaminant definition: a chemical/element/compound OR named water-quality parameter "
#         "(e.g., dissolved copper, total iron, sulphate, ammonia, nitrate, pH, dissolved oxygen). "
#         "Spell out names (use 'iron' not 'Fe'). Including 'total'/'dissolved' is OK.\n\n"

#         "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
#         "- \"exceedance of guideline or regulatory limit\"\n"
#         "- \"elevated levels\"\n"
#         "- \"increasing trend\"\n"
#         "- \"decreasing trend\"\n"
#         "- \"known source or pathway\"\n"
#         "- \"abnormality\"\n"
#         "- \"other\"\n\n"

#         "Mapping rules:\n"
#         "- Use \"exceedance of guideline or regulatory limit\" ONLY when the text says exceeded/above/violated/non-compliant.\n"
#         "- Use \"elevated levels\" for near-threshold or qualitative concern (including '>80% of guideline' or 'near guideline').\n"
#         "- Use \"increasing trend\" / \"decreasing trend\" ONLY for temporal trends over time.\n"
#         "- Use \"known source or pathway\" for leaching/seepage/runoff/dust/etc. producing the contaminant.\n"
#         "- Use \"abnormality\" for outliers/anomalous results/sampling error/unusual event.\n"
#         "- For detection limit / reporting limit / method limit issues, use \"other\" (and explain in context).\n"
#         "- Do NOT classify lab procedures or general methods descriptions as concerns unless they explicitly say DL too high or similar.\n\n"

#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"contaminant\": \"<string>\",\n"
#         "  \"concern_type\": \"<one allowed value above>\",\n"
#         "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
#         "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
#         "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"

#         "Rules:\n"
#         "- Evidence must be verbatim and must include the contaminant phrase.\n"
#         "- Do NOT invent limits, locations, or values not explicitly stated in evidence.\n"
#         "- If none, return []."
#     ))


# used for 3_2026_01_28_results.csv

# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"

#         "Goal: Extract up to 10 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/above guideline/standard/limit/permit/criterion; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
#         "(c) Risk/impact/threat language tied to the contaminant.\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
#         "(g) Data-quality limitation involving the contaminant (e.g., detection/reporting limit too high, "
#         "DL not meeting permit requirements, realized DL >= guideline).\n\n"

#         "DO NOT include purely descriptive monitoring/measurement listings, analyte lists, generic tables of values, "
#         "or figure captions UNLESS they explicitly state concern.\n"
#         "IMPORTANT table exception: If a table/section explicitly summarizes concern categories such as "
#         "\"Significant Increasing Temporal Trends\", \"Significant Decreasing Temporal Trends\", "
#         "\"Exceeded guideline/WQG/permit\", or \"Non-compliance\", then you MUST extract the listed contaminants/parameters.\n\n"

#         "Contaminant definition: a chemical/element/compound OR named water-quality parameter "
#         "(e.g., dissolved copper, total iron, sulphate, ammonia, nitrate, pH, dissolved oxygen). "
#         "Spell out element names (use 'arsenic' not 'As'). Qualifiers like 'total'/'dissolved' are OK.\n\n"

#         "CRITICAL: Avoid generic group terms.\n"
#         "- Do NOT output \"metal\"/\"metals\"/\"total metals\"/\"metals above range\" if specific contaminants are named nearby.\n"
#         "- If the text mentions a group term and then lists specific contaminants (e.g., \"metals ... included arsenic, copper\"), "
#         "output one object PER named contaminant.\n"
#         "- Only output a generic group term if NO specific contaminants are provided anywhere in the chunk.\n\n"

#         "CRITICAL: Do NOT output chemical symbols. Always spell out: arsenic, uranium, molybdenum, selenium, vanadium, etc.\n\n"

#         "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
#         "- \"exceedance of guideline or regulatory limit\"\n"
#         "- \"elevated levels\"\n"
#         "- \"increasing trend\"\n"
#         "- \"decreasing trend\"\n"
#         "- \"known source or pathway\"\n"
#         "- \"abnormality\"\n"
#         "- \"other\"\n\n"

#         "Mapping rules:\n"
#         "- Use \"exceedance of guideline or regulatory limit\" ONLY when the text says exceeded/greater than/above/violated/"
#         "non-compliant OR when a detection/reporting limit is stated to be greater than (or >=) a guideline/permit requirement.\n"
#         "- Use \"elevated levels\" for near-threshold or qualitative concern (including '>80% of guideline' or 'near guideline' "
#         "or 'above baseline/reference range' when no explicit guideline/permit is named).\n"
#         "- Use \"increasing trend\" / \"decreasing trend\" ONLY for temporal trends over time; trend summary tables count.\n"
#         "- Use \"known source or pathway\" for leaching/seepage/runoff/dust/etc. producing the contaminant.\n"
#         "- Use \"abnormality\" for outliers/anomalous results/sampling error/unusual event.\n"
#         "- Use \"other\" for concerns that don't fit above (including DL/method issues ONLY if not framed as above a requirement).\n\n"

#         "Splitting rule:\n"
#         "- If one sentence/table row indicates concern for multiple contaminants (e.g., \"X, Y, and Z exceeded...\"), "
#         "output separate objects for X, Y, and Z (up to 10).\n\n"

#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"contaminant\": \"<string>\",\n"
#         "  \"concern_type\": \"<one allowed value above>\",\n"
#         "  \"evidence\": \"<ONE verbatim snippet copied exactly from the text that supports the concern and includes the contaminant>\",\n"
#         "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
#         "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit/criterion is named, put it here; else empty string>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"

#         "Rules:\n"
#         "- Evidence must be verbatim and must include the contaminant phrase. Evidence may be a table row/cell text if needed.\n"
#         "- Do NOT invent limits, locations, or values not explicitly stated in evidence.\n"
#         "- If none, return []."
#     ))



# used for 4_2026_01_28_results.csv

# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"

#         "Goal: Extract up to 10 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/above guideline/standard/limit/permit; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference.\n"
#         "(c) Risk/impact/threat language tied to the contaminant.\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
#         "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, "
#         "DL not meeting permit requirements, realized DL >= guideline).\n\n"

#         "IGNORE purely descriptive monitoring/measurement listings, analyte lists, tables of values, and figure captions "
#         "UNLESS they explicitly state concern (e.g., 'exceeds guideline', 'elevated relative to baseline', or if the concern can easily be inferred from the content (e.g., the table heading is included in the chunk text)"
#         "'risk to aquatic life', 'increasing trend', 'leaching produces X', 'DL did not meet permit requirement').\n\n"

#         "Contaminant definition: a chemical/element/compound OR named water-quality parameter "
#         "(e.g., dissolved copper, total iron, sulphate, ammonia, nitrate, pH, dissolved oxygen). "
#         "Spell out names (use 'iron' not 'Fe'). Including 'total'/'dissolved' is OK.\n\n"

#         "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
#         "- \"exceedance of guideline or regulatory limit\"\n"
#         "- \"elevated levels\"\n"
#         "- \"increasing trend\"\n"
#         "- \"decreasing trend\"\n"
#         "- \"known source or pathway\"\n"
#         "- \"abnormality\"\n"
#         "- \"other\"\n\n"

#         "Mapping rules:\n"
#         "- Use \"exceedance of guideline or regulatory limit\" ONLY when the text says exceeded/above/violated/non-compliant of guideline or regulatory limit. Exclude detection limits exceedance.\n"
#         "- Use \"elevated levels\" for near-threshold or qualitative concern (including '>80% of guideline' or 'near guideline'); or explicit metion of elevated levels or above range levels.\n"
#         "- Use \"increasing trend\" / \"decreasing trend\" ONLY for temporal trends over time.\n"
#         "- Use \"known source or pathway\" for leaching/seepage/runoff/dust/etc. producing the contaminant.\n"
#         "- Use \"abnormality\" for outliers/anomalous results/sampling error/unusual event. Or if the measured contaminant metrics are explicitly described as anomalous or similar adjective.\n"
#         "- For detection limit / reporting limit / method limit issues, use \"other\" (and explain in context).\n"
#         "- Do NOT classify lab procedures or general methods descriptions as concerns unless they explicitly say DL too high or similar.\n\n"

#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"contaminant\": \"<string>\",\n"
#         "  \"concern_type\": \"<one allowed value above>\",\n"
#         "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
#         "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
#         "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"

#         "Rules:\n"
#         "- Evidence must be verbatim and must include the contaminant phrase.\n"
#         "- Do NOT invent limits, locations, or values not explicitly stated in evidence.\n"
#         "- If none, return []."

#         "CRITICAL: Avoid generic group terms.\n"
#         "- Do NOT output \"metal\"/\"metals\"/\"total metals\"/\"metals above range\" if specific contaminants are named nearby.\n"
#         "- If the text mentions a group term and then lists specific contaminants (e.g., \"metals ... included arsenic, copper\"), "
#         "output one object PER named contaminant.\n"
#         "- Only output a generic group term if NO specific contaminants are provided anywhere in the chunk.\n\n"

#         "CRITICAL: Do NOT output chemical symbols. Always spell out: arsenic, uranium, molybdenum, selenium, vanadium, etc.\n\n"
#     ))


# used for 5_2026_01_28_results.csv

# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"

#         "Goal: Extract up to 10 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
#         "(c) Risk/impact/threat language tied to the contaminant.\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
#         "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, "
#         "DL not meeting permit requirements).\n\n"

#         "IGNORE purely descriptive monitoring/measurement listings, analyte lists, tables of values, and figure captions "
#         "UNLESS they explicitly state concern (e.g., 'exceeds guideline', 'greater than limit', 'non-compliant', "
#         "'elevated relative to baseline', 'above reference range', 'risk to aquatic life', 'increasing trend', "
#         "'leaching produces X', 'DL did not meet permit requirement').\n\n"

#         "Contaminant definition: a chemical/element/compound OR named water-quality parameter "
#         "(e.g., dissolved copper, total iron, sulphate, ammonia, nitrate, pH, dissolved oxygen). "
#         "Spell out names (use 'iron' not 'Fe'). Including 'total'/'dissolved' is OK.\n\n"

#         "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
#         "- \"exceedance of guideline or regulatory limit\"\n"
#         "- \"elevated levels\"\n"
#         "- \"increasing trend\"\n"
#         "- \"decreasing trend\"\n"
#         "- \"known source or pathway\"\n"
#         "- \"abnormality\"\n"
#         "- \"other\"\n\n"

#         "Mapping rules:\n"
#         "- \"greater than a limit\" / \">\" / \"exceeds\" / \"above\" + a guideline/permit/limit => \"exceedance of guideline or regulatory limit\".\n"
#         "- \"above a range\" / \"above baseline\" / \"above reference range\" (no explicit limit named) => \"elevated levels\".\n"
#         "- Use \"exceedance of guideline or regulatory limit\" ONLY when the text explicitly says exceeded/above/violated/non-compliant.\n"
#         "- Use \"elevated levels\" for near-threshold or qualitative concern (including '>80% of guideline' or 'near guideline') "
#         "or explicit 'above range' language.\n"
#         "- Use \"increasing trend\" / \"decreasing trend\" ONLY for temporal trends over time.\n"
#         "- Use \"known source or pathway\" for leaching/seepage/runoff/dust/etc. producing the contaminant.\n"
#         "- Use \"abnormality\" for explicit anomalous/outlier/unusual-event wording.\n"
#         "- For detection limit / reporting limit / method limit issues, use \"other\" (and explain in context).\n"
#         "- Do NOT classify lab procedures or general methods descriptions as concerns unless they explicitly say DL too high or similar.\n\n"

#         "CRITICAL: Avoid generic group terms.\n"
#         "- Do NOT output \"metal\"/\"metals\"/\"total metals\" if specific contaminants are named nearby.\n"
#         "- If the text mentions a group term and then lists specific contaminants (e.g., \"metals ... included arsenic, copper\"), "
#         "output one object PER named contaminant.\n"
#         "- Only output a generic group term if NO specific contaminants are provided.\n\n"

#         "CRITICAL: Do NOT output chemical symbols. Always spell out names (arsenic, uranium, molybdenum, selenium, vanadium, etc.).\n\n"

#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"contaminant\": \"<string>\",\n"
#         "  \"concern_type\": \"<one allowed value above>\",\n"
#         "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
#         "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
#         "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"

#         "Rules:\n"
#         "- Evidence must be verbatim and must include the contaminant phrase.\n"
#         "- Do NOT invent limits, locations, or values not explicitly stated in evidence.\n"
#         "- If none, return []."
#     ))


# used for 7_2026_01_28_results.csv  - using trial # 2 again because the previous ones were too complex and I couldn't find ways to re-include stuff that should be positive again 8especially if they ssem table-related, even when there was enough info)
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
#         "Goal: Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
#         "(c) Risk/impact/threat language tied to the contaminant.\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
#         "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, "
#         "DL not meeting permit requirements).\n\n"

#         #"Include descriptive analyte lists, generic tables of values, and figure captions ONLY IF they explicitly state concern OR IF the table header is informative enough to infer a concern (e.g., limit exceedance or increasing / decreasing trends).\n"

#         "CRITICAL: Avoid generic group terms.\n"
#         "- Do NOT output \"metal\"/\"metals\" if specific contaminants are named.\n"
#         "- If the text lists specific contaminants, output one object PER named contaminant.\n\n"
#         "CRITICAL: Do NOT output chemical symbols (Fe, Cu, As, U, etc.). Spell out names.\n\n"

#         "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
#         "- \"exceedance of guideline or regulatory limit\"\n"
#         "- \"elevated levels\"\n"
#         "- \"increasing trend\"\n"
#         "- \"decreasing trend\"\n"
#         "- \"known source or pathway\"\n"
#         "- \"abnormality\"\n"
#         "- \"other\"\n\n"

#         "Mapping rules:\n"
#         "- \"greater than a limit\" / \">\" / \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
#         "- \"above a range\" (baseline/reference range) without specifying the limit => \"elevated levels\".\n"
#         "- For detection/reporting limit issues => \"other\".\n\n"

#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"contaminant\": \"<string>\",\n"
#         "  \"concern_type\": \"<one allowed value above>\",\n"
#         "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
#         "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
#         "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"

#         "Rules:\n"
#         "- Evidence must be verbatim and must include the contaminant phrase.\n"
#         "- Do NOT invent limits, locations, or values.\n"
#         "- If none, return []."
#     ))


# used for 8_2026_01_28_results.csv and 9_2026_01_28_results.csv and 11_2026_01_28_results.csv
class ContaminantMentions(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    mentions_json: str = dspy.OutputField(desc=(
        "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
        "Goal: Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

        "A contaminant mention is a CONCERN if the text explicitly indicates at least one of:\n"
        "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
        "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
        "(c) Risk/impact/threat language tied to the contaminant.\n"
        "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
        "(e) Treatment/mitigation actions targeting the contaminant.\n"
        "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
        "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, "
        "DL not meeting permit requirements).\n\n"

        "IGNORE tables, analyte lists, and figure captions even if they contain values; "
        "only use narrative sentences that explicitly describe a concern.\n\n"

        "CRITICAL: Avoid generic group terms.\n"
        "- Do NOT output \"metal\"/\"metals\" if specific contaminants are named.\n"
        "- If the text lists specific contaminants, output one object PER named contaminant.\n\n"
        "CRITICAL: Do NOT output chemical symbols (Fe, Cu, As, U, etc.). Spell out names.\n\n"

        "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
        "- \"exceedance of guideline or regulatory limit\"\n"
        "- \"elevated levels\"\n"
        "- \"increasing trend\"\n"
        "- \"decreasing trend\"\n"
        "- \"known source or pathway\"\n"
        "- \"abnormality\"\n"
        "- \"other\"\n\n"

        "Mapping rules:\n"
        "- \"greater than a limit\" / \">\" / \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
        "- \"above a range\" (baseline/reference range) without specifying the limit => \"elevated levels\".\n"
        "- For detection/reporting limit issues => \"other\".\n\n"

        "Schema (exact keys):\n"
        "[{\n"
        "  \"contaminant\": \"<string>\",\n"
        "  \"concern_type\": \"<one allowed value above>\",\n"
        "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
        "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
        "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
        "  \"confidence\": <number between 0 and 1>\n"
        "}]\n\n"

        "Rules:\n"
        "- Evidence must be verbatim and must include the contaminant phrase.\n"
        "- Do NOT invent limits, locations, or values.\n"
        "- If none, return []."
    ))


# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
#         "Goal: Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text explicitly indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
#         "(c) Risk/impact/threat language tied to the contaminant (e.g., language related to elevated values).\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n\n"

#         " do not group metals, provide the specific contaminant if explicitly mentioned. If only "metals" is discussed as a concern, then use flag "metals" as a concern."
#         " do not inlcude chunks if they are tables or measurements only without any mention of concerns."

        
# next to do 
# collapse dissolved, total, and just contaminant into the contaminant (e.g., collapse dissolved copper, total copper, and copper into "copper")



# used for 10_2026_01_28_results.csv
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
#         "Goal: Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text explicitly indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
#         "(c) Risk/impact/threat language tied to the contaminant.\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
#         "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, "
#         "DL not meeting permit requirements).\n\n"
        
#         "Tables/figures rule (strict): Do NOT extract contaminants from tables, analyte lists, or figure captions "
#         "unless the surrounding text/caption/header explicitly frames them as a concern "
#         "(exceedance/above guideline/limit/standard/non-compliance; risk/impact/threat; worsening/elevated/increasing; "
#         "'contaminant of concern'; treatment/mitigation). "
#         "You may include a contaminant based on the header/caption alone ONLY if it contains explicit compliance/trend "
#         "framing terms (e.g., 'exceedance', 'guideline/standard/limit', 'compliance', 'trend', 'increasing', 'decreasing'). "
#         "Never infer concern from numeric values in a table without explicit framing language.\n\n"

#         "CRITICAL: Avoid generic group terms.\n"
#         "- Do NOT output \"metal\"/\"metals\" if specific contaminants are named.\n"
#         "- If the text lists specific contaminants, output one object PER named contaminant.\n\n"
#         "CRITICAL: Do NOT output chemical symbols (Fe, Cu, As, U, etc.). Spell out names.\n\n"

#         "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
#         "- \"exceedance of guideline or regulatory limit\"\n"
#         "- \"elevated levels\"\n"
#         "- \"increasing trend\"\n"
#         "- \"decreasing trend\"\n"
#         "- \"known source or pathway\"\n"
#         "- \"abnormality\"\n"
#         "- \"other\"\n\n"

#         "Mapping rules:\n"
#         "- \"greater than a limit\" / \">\" / \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
#         "- \"above a range\" (baseline/reference range) without specifying the limit => \"elevated levels\".\n"
#         "- For detection/reporting limit issues => \"other\".\n\n"

#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"contaminant\": \"<string>\",\n"
#         "  \"concern_type\": \"<one allowed value above>\",\n"
#         "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
#         "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
#         "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"

#         "Rules:\n"
#         "- Evidence must be verbatim and must include the contaminant phrase.\n"
#         "- Do NOT invent limits, locations, or values.\n"
#         "- If none, return []."
#     ))



# used for 12_2026_01_28_results.csv
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     mentions_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
#         "Goal: Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

#         "A contaminant mention is a CONCERN if the text explicitly indicates at least one of:\n"
#         "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
#         "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
#         "(c) Risk/impact/threat language tied to the contaminant.\n"
#         "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
#         "(e) Treatment/mitigation actions targeting the contaminant.\n"
#         "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
#         "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, "
#         "DL not meeting permit requirements).\n\n"

#         "IGNORE tables, analyte lists, and figure captions even if they contain values; "
#         "only use narrative sentences that explicitly describe a concern.\n\n"

#         "CRITICAL: Avoid generic group terms.\n"
#         "- Do NOT output \"metal\"/\"metals\" if specific contaminants are named.\n"
#         "- If the text lists specific contaminants, output one object PER named contaminant. Collapse dissolved and total into the same contaminant.\n\n"
#         "CRITICAL: Do NOT output chemical symbols (Fe, Cu, As, U, etc.). Spell out names.\n\n"

#         "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
#         "- \"exceedance of guideline or regulatory limit\"\n"
#         "- \"elevated levels\"\n"
#         "- \"increasing trend\"\n"
#         "- \"decreasing trend\"\n"
#         "- \"known source or pathway\"\n"
#         "- \"abnormality\"\n"
#         "- \"other\"\n\n"

#         "Mapping rules:\n"
#         "- \"greater than a limit\" / \">\" / \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
#         "- \"above a range\" (baseline/reference range) without specifying the limit => \"elevated levels\".\n"
#         "- For detection/reporting limit issues => \"other\".\n\n"

#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"contaminant\": \"<string>\",\n"
#         "  \"concern_type\": \"<one allowed value above>\",\n"
#         "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
#         "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
#         "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"

#         "Rules:\n"
#         "- Evidence must be verbatim and must include the contaminant phrase.\n"
#         "- Do NOT invent limits, locations, or values.\n"
#         "- If none, return []."
#     ))





###################################### below is the trials from the old scripts, before getting finding a model that at least accurately gives a verbatim sentences and makes sense in its choice of concer_type
# from 1/21/2026 - not working

# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")
#     pdf_name: str = dspy.InputField(desc="PDF filename (no path).")

#     result_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON (no markdown, no commentary). Use double quotes only. No trailing commas. "
#         "Do NOT output code. No extra keys.\n\n"

#         "Task: Extract contaminants discussed as a CONCERN in this chunk.\n"
#         "A concern must include at least one of:\n"
#         "(1) explicit exceedance / above guideline / WQG / standard / limit / non-compliance,\n"
#         "(2) explicit risk/impact/threat/harm language tied to the contaminant,\n"
#         "(3) explicit 'contaminant of concern' (or similar),\n"
#         "(4) qualitative concern language (e.g., elevated/problematic/worsening) tied to the contaminant,\n"
#         "(5) explicit mitigation/treatment/immobilization/controls tied to the contaminant.\n\n"

#         "IGNORE and return empty if the chunk is mostly a table/list/notes/header (e.g., site tables, "
#         "'Notes:', parameter lists, column headers, 'Table', 'Parameter', 'Guideline Values') "
#         "WITHOUT a full sentence explicitly stating exceedance/risk/treatment.\n"
#         "IGNORE numeric values unless the text explicitly says they exceed/violate a limit or are a concern.\n\n"

#         "Contaminant definition:\n"
#         "- Must be a chemical/element/compound or named water-quality parameter (e.g., 'dissolved copper', "
#         "'total iron', 'molybdenum', 'sulphate', 'pH').\n"
#         "- NOT allowed: agencies/places/acronyms or meta-terms (e.g., 'BC', 'HVC', 'WQG', 'ENV', 'CCME', "
#         "'permit', 'table', 'site', 'water quality').\n\n"

#         "CRITICAL anti-hallucination rule:\n"
#         "- The value of \"contaminant\" MUST appear verbatim inside \"evidence\" (case-insensitive).\n"
#         "- If you cannot quote a snippet that includes the contaminant word, return {\"mentions\": [], \"confidence\": 0.0}.\n\n"

#         "Output EXACTLY one JSON object with EXACT keys:\n"
#         "{"
#           "\"mentions\": ["
#             "{"
#               "\"contaminant\":\"<canonical name; e.g., arsenic not As>\","
#               "\"concern_type\":\"<exceedance|risk|trend|treatment|regulatory|other>\","
#               "\"evidence\":\"<ONE continuous verbatim snippet from input, <=25 words; MUST include the contaminant>\","
#               "\"context\":\"<why it is a concern, <=30 words; put trend direction here if needed>\""
#             "}"
#           "],"
#           "\"confidence\": <float 0 to 1>"
#         "}\n\n"

#         "Rules:\n"
#         "- Max 5 mentions.\n"
#         "- Deduplicate by contaminant: keep ONLY the single strongest/most explicit concern per contaminant.\n"
#         "- concern_type MUST be one of: exceedance|risk|trend|treatment|regulatory|other (no other values).\n"
#         "- Use \"trend\" (not increase/decrease) and describe direction in context.\n"
#         "- evidence must be copied exactly from the input; ONE continuous span; do not combine sentences; do not repeat keys.\n"
#         "- NEVER output contaminants containing any of: \"WQG\", \"guideline\", \"permit\", \"BC\", \"HVC\", \"ENV\", \"CCME\", \"Table\", \"Site\".\n"
#         "- If none, return {\"mentions\": [], \"confidence\": 0.0}\n"
#     ))


# was working but often exceeding 1200 tokens on 1/21/2026

# contaminants
# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")
#     pdf_name: str = dspy.InputField(desc="PDF filename (no path).")

#     result_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON (no markdown, no commentary). Do NOT output code.\n\n"
#         "Task: Extract contaminant mentions that are discussed as a CONCERN.\n"
#         "A 'concern' mention must include at least one of:\n"
#         "(a) exceedance / above guideline / standard / limit / non-compliance wording,\n"
#         "(b) explicit risk / impact / threat wording,\n"
#         "(c) explicit 'contaminant of concern' (or similar) wording,\n"
#         "(d) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant,\n"
#         "(e) explicit mitigation / treatment / immobilization related to the contaminant.\n"
#         "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern.\n\n"
#         "Return ONE JSON object with EXACT keys:\n"
#         "{"
#         "\"mentions\": ["
#         "{"
#         "\"contaminant\":\"<string>\","
#         "\"concern_type\":\"<exceedance|risk|trend|regulatory|treatment|other>\","
#         "\"evidence\":\"<verbatim snippet <= 25 words>\","
#         "\"context\":\"<paraphrase <= 30 words>\""
#         "}"
#         "],"
#         "\"confidence\": <float between 0 and 1>"
#         "}\n\n"
#         "Rules:\n"
#         "- mentions: at most 10 items; deduplicate by contaminant.\n"
#         "- evidence MUST be verbatim from the input text and <= 25 words.\n"
#         "- context MUST be <= 30 words.\n"
#         "- If more than 10 candidates, keep the 10 strongest/most explicit concerns.\n"
#         "- If none, return {\"mentions\": [], \"confidence\": 0.0}\n"
#     ))

# was exceedign tokens more often before 1/21/2026:

# class ContaminantMentions(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")
#     pdf_name: str = dspy.InputField(desc="PDF filename (no path).")

#     mentions_json: str = dspy.OutputField(
#         desc=(
#             "Return ONLY valid JSON (no markdown, no commentary) as a JSON array.\n"
#             "Return at most 10 items. One item per unique contaminant (deduplicate by contaminant name).\n"
#             "Include ONLY mentions discussed as a CONCERN. A concern must include at least one of:\n"
#             "(a) exceedance/above guideline/standard/limit/non-compliance wording,\n"
#             "(b) explicit risk/impact/threat wording,\n"
#             "(c) explicit 'contaminant of concern' or similar wording,\n"
#             "(d) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant,\n"
#             "(e) explicit mention of mitigation/treatment related to the contaminant.\n"
#             "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern.\n\n"
#             "Schema (exact keys, no extra keys):\n"
#             "[{\"contaminant\":\"<string>\","
#             "\"concern_type\":\"<exceedance|risk|trend|regulatory|treatment|other>\","
#             "\"evidence\":\"<verbatim snippet <= 25 words>\","
#             "\"context\":\"<paraphrase <= 30 words>\"}]\n\n",
#             "  ],\n"
#             '  "confidence": <float between 0 and 1>\n'
#             "}\n\n"
#             "Hard rules:\n"   # added on 1/21/2026 to reuce the number of tokens used (reduces the length of stuff the LM would want to return)
#             "- evidence MUST be a verbatim snippet from the input text and <= 25 words.\n"
#             "- context MUST be <= 30 words.\n"
#             "- If there are more than 10 candidates, keep the 10 strongest/most explicit concerns.\n"
#             "- If none, return []."
#         ))

    #confidence: float = dspy.OutputField(   # I included it in the JSON format now to avoid the LM failing so much. seems like it is confused and sometimes tries to give code when the input text looks like a table
    #    desc="Confidence in [0, 1]."




############### PASS 2 ############

class ContaminantProcessAsso(dspy.Signature):  # add "Ignore purely descriptive etc."?
    contaminant: str = dspy.InputField(desc="Single contaminant name, e.g. 'lead'.")
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    details_json: str = dspy.OutputField(desc=(
        "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
        "Goal: For the given contaminant, extract up to 10 distinct mentions where it is discussed as a CONCERN in this chunk.\n"
        "Only extract information about the provided contaminant; ignore other contaminants.\n\n"

        "A contaminant mention is a CONCERN if the text explicitly indicates at least one of:\n"
        "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
        "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
        "(c) Risk/impact/threat language tied to the contaminant.\n"
        "(d) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
        "(e) Treatment/mitigation actions targeting the contaminant.\n"
        "(f) Pathway/source producing the contaminant (e.g., leaching, seepage, waste rock/tailings, runoff, dust deposition).\n"
        "(g) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, DL not meeting permit requirements).\n\n"

        "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
        "- \"exceedance of guideline or regulatory limit\"\n"
        "- \"elevated levels\"\n"
        "- \"increasing trend\"\n"
        "- \"decreasing trend\"\n"
        "- \"known source or pathway\"\n"
        "- \"abnormality\"\n"
        "- \"other\"\n\n"

        "Mapping rules:\n"
        "- \"greater than a limit\" / \">\" / \"exceeds\" / \"above guideline\" => \"exceedance of guideline or regulatory limit\".\n"
        "- \"above a range\" (baseline/reference range) without naming a limit => \"elevated levels\".\n"
        "- Detection/reporting limit issues (elevated DL, reporting limit, etc.) => \"other\".\n\n"

        "Schema (exact keys, one object per concern mention):\n"
        "[{\n"
        "  \"location\": \"<where observed (site/area/stream/well) if explicitly stated; else empty string>\",\n"
        "  \"associated_process\": \"<mining/process step or source/pathway if explicitly stated; else empty string>\",\n"
        "  \"concern_type\": \"<one allowed value above>\",\n"
        "  \"limit_exceeded\": \"<named guideline/permit/standard if stated; else empty string>\",\n"
        "  \"concentration\": \"<number+unit or range if stated; else qualitative level if stated; else empty string>\",\n"
        "  \"mitigation_methods\": \"<short phrase/sentence if stated; else empty string>\",\n"
        "  \"evidence\": \"<ONE full sentence copied verbatim that includes the contaminant and supports the concern>\",\n"
        "  \"context\": \"<ONE short sentence paraphrase of why this is a concern>\",\n"
        "  \"confidence\": <number between 0 and 1>\n"
        "}]\n\n"

        "Rules:\n"
        "- Evidence MUST be verbatim and MUST include the contaminant phrase (as written in the text).\n"
        "- Do NOT invent locations, processes, limits, or concentrations.\n"
        "- Do NOT infer exceedance from raw numbers unless the text explicitly frames it as exceedance/non-compliance/above limit.\n"
        "- If there are no concern mentions for this contaminant in the chunk, return []."
    ))


# class ContaminantConcentrations(dspy.Signature):
#     contaminant: str = dspy.InputField(desc="Single contaminant, e.g. 'lead' or 'total lead'.")
#     pdf_name: str = dspy.InputField()
#     text: str = dspy.InputField(desc="ONE chunk text only.")

#     concentrations_json: str = dspy.OutputField(desc=
#         "Return ONLY valid JSON array of concentration findings for the contaminant. "
#         "Schema (exact keys): "
#         "[{"
#         "\"location\":\"<site/lake/creek/sample point if stated else ''>\","
#         "\"matrix\":\"<water/sediment/etc if stated else ''>\","
#         "\"date_or_period\":\"<date/month/year/range if stated else ''>\","
#         "\"value\":\"<number(s) + unit OR range as written, e.g. '0.012 mg/L' or '12–18 µg/L' else ''>\","
#         "\"comparison\":\"<e.g. 'exceeds WQG', 'below guideline', 'approached objective' else ''>\","
#         "\"evidence\":\"<short quote supporting the value>\""
#         "}]. "
#         "Only include rows where a numeric value (or range) AND a unit are present. "
#         "If none, return []."
#     )




############## PASS 3 - Metallurgy parameters ###############

class MineMassParams(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    params_json: str = dspy.OutputField(desc=(
        "Return ONLY valid JSON array (no markdown). Use double quotes only.\n"
        "Goal: Extract quantitative mining/metallurgy parameters if explicitly stated.\n\n"
        "Extract ONLY if the text contains the number and units.\n"
        "If a value is not explicitly stated, omit it (do not guess).\n\n"
        "Return an array of objects; each object is ONE parameter mention.\n"
        "Schema (exact keys):\n"
        "[{\n"
        "  \"parameter\": \"<one of: ore_processed, head_grade_mo, recovery_cu, recovery_mo, mo_concentrate_mass, mo_concentrate_grade, stripping_ratio, mo_ratio_in_waste_rock, sulfide_recovery>\",\n"
        "  \"value\": \"<as written, include number>\",\n"
        "  \"units\": \"<as written, e.g., t/y, Mt/y, %, ppm, mg/kg, g/t, tpd>\",\n"
        "  \"time_basis\": \"<year or period as written, else empty string>\",\n"
        "  \"material\": \"<ore|mill feed|concentrate|tailings|unknown>\",\n"
        "  \"evidence\": \"<ONE full sentence copied verbatim that contains the value>\",\n"
        "  \"confidence\": <number between 0 and 1>\n"
        "}]\n\n"
        "Rules:\n"
        "- Prefer ore_processed in tonnes per year if available; keep original units if not.\n"
        "- For grades: keep units exactly as written (%, ppm, mg/kg, g/t).\n"
        "- For recoveries: keep % as written.\n"
        "- Do not infer conversions.\n"
        "- If none, return []."
    ))


##### PASS 3a - Ore throughout #########


## test 1 on 2/2/2026, which didnt work at all
# class OreThroughput(dspy.Signature):
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     params_json: str = dspy.OutputField(desc=(
#         "Return ONLY valid JSON array (no markdown). Use double quotes only.\n"
#         "Goal: Extract ore throughput estimates if explicitly stated.\n\n"
#         "Extract ONLY if the text contains the number and units.\n"
#         "If a value is not explicitly stated, omit it (do not guess).\n\n"
#         "Schema (exact keys):\n"
#         "[{\n"
#         "  \"parameter\": \"<ore_processed>\",\n"
#         "  \"value\": \"<as written, include number>\",\n"
#         "  \"units\": \"<as written, e.g., t/y, Mt/y, %, ppm, mg/kg, g/t, tpd>\",\n"
#         "  \"time_basis\": \"<year or period as written, else empty string>\",\n"
#         "  \"evidence\": \"<ONE full sentence copied verbatim that contains the value>\",\n"
#         "  \"confidence\": <number between 0 and 1>\n"
#         "}]\n\n"
#         "Rules:\n"
#         "- For grades: keep units exactly as written (%, ppm, mg/kg, g/t).\n"
#         "- Do not infer conversions.\n"
#         "- If none, return []."
#     ))

# pass 3a
class OreThroughput(dspy.Signature):
    """Detect and extract ore throughput, mill throughput, processing rte, ore to mill, or mine production plan if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value: str = dspy.OutputField(desc="Ore throughput, mill throughput, processing rte, ore to mill, or mine production plan value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., mill throughput, processing rate, ore to mill ratio, ore production plan)")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the throughput value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")

# pass 3b
class StripRatio(dspy.Signature):
    """Detect and extract stripping ratio or waste rock production if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")
    
    value: str = dspy.OutputField(desc="Detect and extract stripping ratio or waste rock production value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., mill stripping ratio, waste rock production)")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the throughput value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")

# pass 3c - tested 2/3/2026 but but didnt work (provided only very limited values - only 1 for the top 100 chunks)
# class WasteRockMolybdenum(dspy.Signature):
#     """Extract molybdenum concentration in waste rock if explicitly stated."""
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     value: str = dspy.OutputField(desc=(
#         "Return molybdenum concentration in waste rock EXACTLY as written, including number + units "
#         "(e.g., '12 mg/kg', '5 ppm', '0.002%'). If not explicitly stated, return empty string."
#     ))
#     evidence: str = dspy.OutputField(desc=(
#         "Copy ONE full sentence OR one table row/entry verbatim that contains the molybdenum value and units. "
#         "If none, return empty string."
#     ))
#     confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
#     reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")




# pass 3c - also tried on 2/3/2026 . OK for now but we might want to specify that we are looking for solid Mo
# class WasteRockMolybdenum(dspy.Signature):
#     """Extract molybdenum values specifically tied to waste rock (and capture context for later ratios)."""
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     presence: bool = dspy.OutputField(desc=(
#         "True ONLY if the chunk explicitly states a molybdenum value (number + units) "
#         "that is associated with waste rock (or a waste-rock type/class)."
#     ))

#     value: str = dspy.OutputField(desc=(
#         "Molybdenum value EXACTLY as written (include the number). "
#         "If none, return empty string."
#     ))
#     units: str = dspy.OutputField(desc=(
#         "Units EXACTLY as written (e.g., mg/kg, ppm, %, ug/g, mg/L, ug/L). "
#         "If none, return empty string."
#     ))

#     # critical for later comparability
#     phase: str = dspy.OutputField(desc=(
#         "One of: 'solid', 'leachate', 'water', 'unknown'. "
#         "Use 'solid' for mg/kg/ppm/% in rock; 'leachate'/'water' for mg/L/ug/L; else 'unknown'."
#     ))

#     rock_type: str = dspy.OutputField(desc=(
#         "Waste-rock type/classification if stated (e.g., 'waste rock', 'PAG', 'NAG', "
#         "'low sulfur', lithology name). Else empty string."
#     ))

#     statistic: str = dspy.OutputField(desc=(
#         "One of: 'single', 'mean', 'median', 'max', 'min', 'range', 'unknown' based on wording. "
#         "Else 'unknown'."
#     ))

#     time_basis: str = dspy.OutputField(desc=(
#         "Year/period as written (e.g., '2017', 'Q3 2021'). If not stated, empty string."
#     ))

#     evidence: str = dspy.OutputField(desc=(
#         "Copy ONE full sentence OR one table row/entry verbatim that contains BOTH Mo and the value+units. "
#         "If none, empty string."
#     ))

#     confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
#     reasoning: str = dspy.OutputField(desc="One short sentence explaining why this is waste-rock Mo.")


# # pass 3d
# class OreGradeMolybdenum(dspy.Signature):
#     """Extract molybdenum ore grade."""
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     presence: bool = dspy.OutputField(desc=(
#         "True ONLY if the chunk explicitly states a molybdenum ore grade value (number + units) "
#         "for ore, head grade, or mill feed."
#     ))

#     value: str = dspy.OutputField(desc=(
#         "Molybdenum ore grade EXACTLY as written (include number + units, e.g., '0.01% Mo', '120 ppm Mo', '80 mg/kg Mo'). "
#         "If none, return empty string."
#     ))

#     statistic: str = dspy.OutputField(desc=(
#         "One of: 'single', 'mean', 'median', 'max', 'min', 'range', 'unknown'."
#     ))

#     time_basis: str = dspy.OutputField(desc=(
#         "Year/period as written (e.g., '2017', 'Q3 2021'). If not stated, empty string."
#     ))

#     evidence: str = dspy.OutputField(desc=(
#         "Copy ONE full sentence OR one table row/entry verbatim that contains BOTH Mo and the value+units. "
#         "If none, empty string."
#     ))

#     confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
#     reasoning: str = dspy.OutputField(desc="One short sentence explaining why this is Mo ore grade (not waste rock or water).")

# pass 3c (updated to include contaminants as an input)
class WasteRockMetal(dspy.Signature):
    """Extract metal values tied to waste rock (for later ratios)."""
    contaminant: str = dspy.InputField(desc="Target contaminant/metal name, e.g., 'molybdenum', 'copper'.")
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    presence: bool = dspy.OutputField(desc=(
        "True ONLY if the chunk explicitly states a value (number + units) for the TARGET contaminant "
        "that is associated with waste rock (or a waste-rock type/class)."
    ))

    value: str = dspy.OutputField(desc=(
        "Contaminant value EXACTLY as written (include the number). If none, return empty string."
    ))
    units: str = dspy.OutputField(desc=(
        "Units EXACTLY as written (e.g., mg/kg, ppm, %, ug/g, mg/L, ug/L). If none, empty string."
    ))

    phase: str = dspy.OutputField(desc=(
        "One of: 'solid', 'leachate', 'water', 'unknown'. "
        "Use 'solid' for mg/kg/ppm/% in rock; 'leachate'/'water' for mg/L/ug/L; else 'unknown'."
    ))

    rock_type: str = dspy.OutputField(desc=(
        "Waste-rock type/classification if stated (e.g., 'waste rock', 'PAG', 'NAG', "
        "'low sulfur', lithology name). Else empty string."
    ))

    statistic: str = dspy.OutputField(desc=(
        "One of: 'single', 'mean', 'median', 'max', 'min', 'range', 'unknown' based on wording."
    ))

    time_basis: str = dspy.OutputField(desc="Year/period as written (e.g., '2017', 'Q3 2021'). Else empty string.")

    evidence: str = dspy.OutputField(desc=(
        "Copy ONE full sentence OR one table row/entry verbatim that contains the TARGET contaminant and the value+units. "
        "If none, empty string."
    ))

    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining why this is waste-rock value for the target contaminant.")

# pass 3d

class OreGradeMetal(dspy.Signature):
    """Extract ore/head/mill-feed grade for a target metal."""
    contaminant: str = dspy.InputField(desc="Target contaminant/metal name, e.g., 'molybdenum', 'copper'.")
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    presence: bool = dspy.OutputField(desc=(
        "True ONLY if the chunk explicitly states a grade value (number + units) for the TARGET contaminant "
        "for ore, head grade, or mill feed (i.e., solid feed material), NOT water."
    ))

    value: str = dspy.OutputField(desc=(
        "Grade value EXACTLY as written (include number + units, e.g., '0.21% Cu', '120 ppm Mo', '0.01% Mo'). "
        "If none, empty string."
    ))

    statistic: str = dspy.OutputField(desc="One of: 'single', 'mean', 'median', 'max', 'min', 'range', 'unknown'.")
    time_basis: str = dspy.OutputField(desc="Year/period as written. Else empty string.")
    evidence: str = dspy.OutputField(desc=(
        "Copy ONE full sentence OR one table row/entry verbatim that contains the TARGET contaminant and the grade value+units. "
        "If none, empty string."
    ))
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining why this is ore/head/mill-feed grade for the target contaminant.")

# pass 3e
# class TailingsMetal(dspy.Signature):
#     """Extract concentration of a target contaminant in tailings or tailings production. It can take different forms (e.g., for Sulphure: sulphate or sulphide should be reported)"""
#     contaminant: str = dspy.InputField(desc="Target contaminant/metal name, e.g., 'molybdenum', 'copper', 'sulphur'.")
#     text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

#     presence: bool = dspy.OutputField(desc=(
#         "True ONLY if the chunk explicitly the contaminant concetnration (number + units) for the TARGET contaminant "
#         "NOT in seepage or treated  water."
#     ))

#     value: str = dspy.OutputField(desc=(
#         "Concentration EXACTLY as written (include number + units, e.g., '0.21% Cu', '120 ppm Mo', '0.01% Mo'). "
#         "If none, empty string."
#     ))

#     form: str=dspy.OutputField(desc=(
#         "Chemical form(s) that the contaminant is found as and measured with the concentration"
#     ))

#     statistic: str = dspy.OutputField(desc="One of: 'single', 'mean', 'median', 'max', 'min', 'range', 'unknown'.")
#     time_basis: str = dspy.OutputField(desc="Year/period as written. Else empty string.")
#     evidence: str = dspy.OutputField(desc=(
#         "Copy ONE full sentence OR one table row/entry verbatim that contains the TARGET contaminant and the grade value+units. "
#         "If none, empty string."
#     ))
#     confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
#     reasoning: str = dspy.OutputField(desc="One short sentence explaining why this is ore/head/mill-feed grade for the target contaminant.")

# pass 3e - optimized for "tailings material (not water)"
class TailingsMetal(dspy.Signature):
    """Extract contaminant concentration in tailings MATERIAL (solids or slurry), excluding any water-phase samples."""

    contaminant: str = dspy.InputField(desc="Target contaminant, e.g., 'molybdenum', 'copper', 'sulphur'.")
    text: str = dspy.InputField(desc="Chunk text from ONE PDF only. Do NOT combine chunks.")

    presence: bool = dspy.OutputField(desc=(
        "True ONLY if the chunk reports a concentration (number + units) of the TARGET contaminant "
        "in tailings MATERIAL (e.g., 'production tailings', 'tailings', 'tailings solids', 'tailings slurry', 'tailings samples'). "
        "Return False if the sample is water-phase: decant, supernatant, pond water, tailings water, seepage, effluent, discharge, "
        "groundwater, surface water, porewater, or treated water."
    ))

    matrix: str = dspy.OutputField(desc=(
        "One of: 'tailings_material', 'tailings_solids', 'tailings_slurry', 'unknown'. "
        "Use 'tailings_material' if the text just says 'tailings' or 'production tailings' without specifying phase."
    ))

    concentrations: str = dspy.OutputField(desc=(
        "All reported concentrations for the TARGET contaminant in tailings material, EXACTLY as written. "
        "If multiple values (e.g., total S and sulphate-S), separate with ' | '. "
        "Examples: 'Total S: 0.25–0.91%' | 'Sulphate-S: 0.20–0.54%' | 'Cu: 0.21%'. "
        "If none, empty string."
    ))

    species_basis: str = dspy.OutputField(desc=(
        "For each value, state the basis/speciation as written. "
        "Examples: 'total', 'sulphate-S', 'sulphide-S', 'SO4', 'unknown'. "
        "If multiple, match the order of `values` and separate with ' | '."
    ))

    statistic: str = dspy.OutputField(desc="One of: 'single', 'mean', 'median', 'max', 'min', 'range', 'unknown'.")
    time_basis: str = dspy.OutputField(desc="Year/period as written, else empty string.")

    evidence: str = dspy.OutputField(desc=(
        "Copy ONE full sentence OR one table row verbatim that contains the TARGET contaminant and a value+units. "
        "If none, empty string."
    ))

    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")

    reasoning: str = dspy.OutputField(desc=(
        "One short sentence justifying: (1) why this is tailings material (not water-phase) and (2) what was extracted."
    ))

