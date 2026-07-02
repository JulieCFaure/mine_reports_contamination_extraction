import dspy

# identified optimal signatures, adapted for final concern type catergories list

# for model="openai/meta-llama/Llama-3.2-3B-Instruct"  and model="ollama/mistral" (local)
# both worked poorly. this is the simplest signature I could find that still has the structure we want. Anything more complex just makes the performance worse.

class ContaminantMentions_ollama(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF.")

    mentions_json: str = dspy.OutputField(
        desc=(
        "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
        "A 'concern' mention must include at least one of: "
        "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
        "(b) explicit 'contaminant of concern' or similar wording, "
        "(c) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
        "(d) explicit mention of the contaminant as a parameter of interest. "
        "(e) explicit mention of the contaminant as a concern related to data quality limitations. "
        "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
        "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
        "Schema (exact keys, no extra keys):\n"
        "[{\n"
        "  \"contaminant\": \"<string>\",\n"
        "  \"concern_type\": \"<exceedance of guideline or regulatory limit|elevated levels|increasing trend|decreasing trend|parameter of interest|data-quality limitation>\",\n"
        "  \"evidence\": \"<verbatim snippet <= 25 words>\",\n"
        "  \"context\": \"<paraphrase <= 30 words>\"\n"
        "}]\n\n"
        )
    )
    
class ContaminantMentions_ollama2(dspy.Signature): # simple rules added
    text: str = dspy.InputField(desc="Chunk text from ONE PDF.")

    mentions_json: str = dspy.OutputField(
        desc=(
        "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
        "A 'concern' mention must include at least one of: "
        "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
        "(b) explicit 'contaminant of concern' or similar wording, "
        "(c) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
        "(d) explicit mention of the contaminant as a parameter of interest. "
        "(e) explicit mention of the contaminant as a concern related to data quality limitations. "
        "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
        "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
        "Schema (exact keys, no extra keys):\n"
        "[{\n"
        "  \"contaminant\": \"<string>\",\n"
        "  \"concern_type\": \"<exceedance of guideline or regulatory limit|elevated levels|increasing trend|decreasing trend|parameter of interest|data-quality limitation>\",\n"
        "  \"evidence\": \"<verbatim snippet <= 25 words>\",\n"
        "  \"context\": \"<paraphrase <= 30 words>\"\n"
        "}]\n"
        "Rules:\n"
        "- Evidence must be verbatim.\n"
        "- Evidence must include the contaminant phrase.\n"
        "- If none, return [].\n\n"
        )
    )

class ContaminantMentions_ollama3(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY valid JSON (no markdown, no commentary) as a JSON array.\n"
            "Return at most 10 items. One item per unique contaminant (deduplicate by contaminant name).\n"
            "Include ONLY mentions discussed as a CONCERN. A concern must include at least one of:\n"
            "(a) exceedance/above guideline/standard/limit/non-compliance wording,\n"
            "(b) explicit 'contaminant of concern' or similar wording,\n"
            "(c) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant,\n"
            "(d) explicit mention of the contaminant as a parameter of interest. "
            "(e) explicit mention of the contaminant as a concern related to data quality limitations. "
            "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern.\n\n"
            "Schema (exact keys, no extra keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<exceedance of guideline or regulatory limit|elevated levels|increasing trend|decreasing trend|parameter of interest|data-quality limitation>\",\n"
            "  \"evidence\": \"<verbatim snippet <= 25 words>\",\n"
            "  \"context\": \"<paraphrase <= 30 words>\",\n"
            "  \"confidence\": <float between 0 and 1>\n"
            "}]\n\n"
            "Hard rules:\n"   # added on 1/21/2026 to reuce the number of tokens used (reduces the length of stuff the LM would want to return)
            "- evidence MUST be a verbatim snippet from the input text and <= 25 words.\n"
            "- context MUST be <= 30 words.\n"
            "- If there are more than 10 candidates, keep the 10 strongest/most explicit concerns.\n"
            "- If none, return []."
        )
    )

# then with Qwen, could get better results with more complexity
# for Qwen 

class ContaminantMentions_Qwen(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    mentions_json: str = dspy.OutputField(desc=(
        "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
        "Goal: Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

        "A contaminant mention is a CONCERN if the text indicates at least one of:\n"
        "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
        "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
        "(c) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
        "(d) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, DL not meeting permit requirements). \n"
        "(e) Mention of the contaminant as a parameter of interest.\n\n"

        "CRITICAL: Avoid generic group terms.\n"
        "- Do NOT output \"metal\"/\"metals\" if specific contaminants are named.\n"
        "- If the text lists specific contaminants, output one object PER named contaminant.\n\n"
        "CRITICAL: Do NOT output chemical symbols (Fe, Cu, As, U, etc.). Spell out names.\n\n"

        "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
        "- \"exceedance of guideline or regulatory limit\"\n"
        "- \"elevated levels\"\n"
        "- \"increasing trend\"\n"
        "- \"decreasing trend\"\n"
        "- \"parameter of interest\"\n"
        "- \"data-quality limitation\"\n\n"

        "Mapping rules:\n"
        "- \"greater than a limit\" / \">\" / \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
        "- \"above a range\" (baseline/reference range) without specifying the limit => \"elevated levels\".\n\n"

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

# now with gpt-oss-120b:together

# good option 1
class ContaminantMentions_gpt_oss_1(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

            "A contaminant mention is a CONCERN if the text explicitly indicates at least one of the following:\n"
            "(a) Exceedance / non-compliance: exceeds, greater than, above guideline, standard, limit, or permit; non-compliance.\n"
            "(b) Elevated / near-threshold: elevated, high, problematic, near guideline, >80% of guideline, or above baseline/reference range.\n"
            "(c) Temporal trend: increasing or decreasing over time. Do NOT use spatial patterns or model-vs-observed comparisons.\n"
            "(d) Data-quality limitation involving the contaminant, e.g. detection limit or reporting limit too high, DL not meeting permit requirements, or insufficient data to verify contaminant presence.\n"
            "(e) Contaminant identified as a parameter of interest.\n\n"

            "Important exclusions:\n"
            "IGNORE tables, figure captions, header blocks, site summaries, analyte lists, or OCR fragments with short broken lines even if they contain values. " #added more exclusion cases
            "Only use narrative sentences that explicitly describe a concern.\n"
            "Do NOT flag mentions that only discuss detectability, e.g. below detection limit, near detection limit, detected, method DL/RL, blanks, or holding times, "
            "unless the text explicitly says this limits interpretation or compliance.\n"
            "Exclude contaminants described as low risk for the receiving environment in the chunk.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output \"metal\" or \"metals\" or \"total metal\" or \"total metals\".\n" # stricter rule on metals
            "- If specific contaminants are listed, output one object PER named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U. Spell out contaminant names.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" when the contaminant is identified as a parameter of interest and no other concern_type applies.\n"
            "- Use \"data-quality limitation\" only when the limitation is tied to a specific contaminant.\n\n"

            "Mapping rules:\n"
            "- \"greater than a limit\", \">\", or \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
            "- \"above a range\" such as baseline or reference range, without a specific regulatory limit => \"elevated levels\".\n"
            "- Detection/reporting limit issues tied to a specific contaminant => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline or permit is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

#good option 2
class ContaminantMentions_gpt_oss_2(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a concern in this chunk.\n\n"

            "Only extract a contaminant if the chunk EXPLICITLY states one of these:\n"
            "(a) exceedance or non-compliance with a guideline, standard, permit, trigger, or limit;\n"
            "(b) elevated/problematic levels, including approaching a guideline or clearly above baseline/reference range;\n"
            "(c) an increasing or decreasing temporal trend for that contaminant;\n"
            "(d) a contaminant-specific data-quality limitation that limits interpretation or compliance assessment;\n"
            "(e) the text explicitly says the contaminant is a parameter of interest.\n\n"

            "Very important abstain rules:\n"
            "- If the chunk is mainly a table, site summary, analyte list, bullet list of parameters, header block, figure caption, or OCR fragment, return [].\n"
            "- Do NOT extract from rows or lists such as 'parameters assessed', 'permitted parameters', 'sampling requirements', or monitoring inventories.\n"
            "- Do NOT extract relative comparisons alone, such as 'highest', 'lower', 'greater than other sites', or 'varied by rock type', unless the text explicitly frames this as elevated/problematic or tied to a guideline/baseline/reference range.\n"
            "- Do NOT flag mentions that only discuss detectability, below detection limit, detection/reporting limits, blanks, holding times, or laboratory handling, unless the text explicitly says this limits interpretation or compliance for a specific contaminant.\n"
            "- Do NOT treat sample contamination examples (e.g. bird faeces, dead birds, overflow, debris) as contaminants.\n"
            "- Do not consider pH, turbidity, dissolved oxygen, bird faeces, dead birds, total organic carbon, dissolved organic carbon as contaminants.\n"
            "- Exclude contaminants explicitly described as low risk / not of concern / not considered further in the receiving environment.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            "Mapping rules:\n"
            "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            "- increasing over time => \"increasing trend\".\n"
            "- decreasing over time => \"decreasing trend\".\n"
            "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- If there is no full narrative sentence supporting the concern, return [].\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

# good option3
class ContaminantMentions_gpt_oss_3(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a concern in this chunk.\n\n"

            "Only extract a contaminant if the chunk EXPLICITLY states one of these:\n"
            "(a) exceedance or non-compliance with a guideline, standard, permit, trigger, or limit;\n"
            "(b) elevated/problematic levels, including approaching a guideline (e.g., > 80\% guideline) or clearly above baseline/reference range;\n" # added 80% guideline
            "(c) an increasing or decreasing temporal trend for that contaminant;\n"
            "(d) a contaminant-specific data-quality limitation that limits interpretation or compliance assessment;\n"
            "(e) the text explicitly says the contaminant is a parameter of interest.\n\n"

            "Very important abstain rules:\n"
            "- If the chunk is mainly a table, site summary, analyte list, bullet list of parameters, header block, figure caption, or OCR fragment, return [].\n" # possible future improvement: make this a bit less strict
            "- Do NOT extract from rows or lists such as 'parameters assessed', 'permitted parameters', 'sampling requirements', or monitoring inventories.\n"
            "- Do NOT extract relative comparisons alone, such as 'highest', 'lower', 'greater than other sites', or 'varied by rock type', unless the text explicitly frames this as elevated/problematic or tied to a guideline/baseline/reference range.\n"
            "- Do NOT flag mentions that only discuss detectability, below detection limit, detection/reporting limits, blanks, holding times, or laboratory handling, unless the text explicitly says this limits interpretation or compliance for a specific contaminant.\n"
            "- Do NOT treat sample contamination examples (e.g. bird faeces, dead birds, overflow, debris) as contaminants.\n"
            "- Do not consider pH, turbidity, dissolved oxygen, bird faeces, dead birds, total organic carbon, dissolved organic carbon as contaminants.\n"
            "- Exclude contaminants explicitly described as low risk / not of concern / not considered further in the receiving environment.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n" # removed other

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            "Mapping rules:\n"
            "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            "- increasing over time => \"increasing trend\".\n"
            "- decreasing over time => \"decreasing trend\".\n"
            "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- If there is no full narrative sentence supporting the concern, return [].\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

# option 4: illustration that changing a few words can make the signature less strict and create a lot of FPs (changes are compared to option 1)
class ContaminantMentions_gpt_oss_4(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

            "A contaminant mention is a CONCERN if the text explicitly indicates at least one of the following:\n"
            "(a) Exceedance / non-compliance: exceeds, greater than, above guideline, standard, limit, or permit; non-compliance.\n"
            "(b) Elevated / near-threshold: elevated, high, problematic, near guideline, >80% of guideline, or above baseline/reference range.\n"
            "(c) Temporal trend: increasing or decreasing over time. Do NOT use spatial patterns or model-vs-observed comparisons.\n"
            "(d) Data-quality limitation involving the contaminant, e.g. detection limit or reporting limit too high, DL not meeting permit requirements, or insufficient data to verify contaminant presence.\n"
            "(e) Contaminant identified as a parameter of interest.\n\n"

            "Important exclusions:\n"
            "IGNORE tables, figure captions, header blocks, or site summaries even if they contain values. " #made this option less strict
            "Only use narrative sentences that explicitly describe a concern.\n"
            "Do NOT flag mentions that only discuss detectability, e.g. below detection limit, near detection limit, detected, method DL/RL, blanks, or holding times, "
            "unless the text explicitly says this limits interpretation or compliance.\n"
            "Exclude contaminants described as low risk for the receiving environment in the chunk.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output \"metal\" or \"metals\" or \"total metal\" or \"total metals\".\n"
            "- If specific contaminants are listed, output one object PER named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U. Spell out contaminant names.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" when the contaminant is identified as a parameter of interest and no other concern_type applies.\n"
            "- Use \"data-quality limitation\" only when the limitation is tied to a specific contaminant.\n\n"

            "Mapping rules:\n"
            "- \"greater than a limit\", \">\", or \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
            "- \"above a range\" such as baseline or reference range, without a specific regulatory limit => \"elevated levels\".\n"
            "- Detection/reporting limit issues tied to a specific contaminant => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline or permit is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )


# option 5: another worse option, with a bit more change (when compared to option 1)
class ContaminantMentions_gpt_oss_5(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

            "A contaminant mention is a CONCERN if the text explicitly indicates at least one of the following:\n"
            "(a) Exceedance / non-compliance: exceeds, greater than, above guideline, standard, limit, or permit; non-compliance.\n"
            "(b) Elevated / near-threshold: elevated, high, problematic, near guideline, >80% of guideline, or above baseline/reference range.\n"
            "(c) Temporal trend: increasing or decreasing over time. Do NOT use spatial patterns or model-vs-observed comparisons.\n"
            "(d) Data-quality limitation involving the contaminant, e.g. detection limit or reporting limit too high, DL not meeting permit requirements, or insufficient data to verify contaminant presence.\n"
            "(e) Contaminant identified as a parameter of interest.\n\n"

            "Important exclusions:\n"
            "IGNORE tables, figure captions, and header blocks even if they contain values. " # made the exclusion less strict
            "Only use narrative sentences that explicitly describe a concern.\n"
            "Do NOT flag mentions that only discuss detectability, e.g. below detection limit, near detection limit, detected, method DL/RL, blanks, or holding times, "
            "unless the text explicitly says this limits interpretation or compliance.\n"
            "Exclude contaminants described as low risk for the receiving environment in the chunk. \n"
            "Do NOT treat pH, temperature, conductivity, turbidity, hardness, alkalinity, or similar water-quality indicators as contaminants.\n\n" # added this to avoid getting pH and TSS

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output \"metal\" or \"metals\" or \"total metal\" or \"total metals\".\n"
            "- If specific contaminants are listed, output one object PER named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U. Spell out contaminant names.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" when the contaminant is identified as a parameter of interest and no other concern_type applies.\n"
            "- Use \"data-quality limitation\" only when the limitation is tied to a specific contaminant.\n"
            
            "Mapping rules:\n"
            "- \"greater than a limit\", \">\", or \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
            "- \"above a range\" such as baseline or reference range, without a specific regulatory limit => \"elevated levels\".\n"
            "- Detection/reporting limit issues tied to a specific contaminant => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline or permit is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

# SEEMS BEST ON TRAIN SET AS OF 3/12/2026 option 6: uses option 3 as a base but is slightly less strict about table text etc so we include more of the full descriptive sentences in lists or near tables/figures
class ContaminantMentions_gpt_oss_6(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a concern in this chunk.\n\n"

            "Only extract a contaminant if the chunk EXPLICITLY states one of these:\n"
            "(a) exceedance or non-compliance with a guideline, standard, permit, trigger, or limit;\n"
            "(b) elevated/problematic levels, including approaching a guideline (e.g., > 80\% guideline) or clearly above baseline/reference range;\n"
            "(c) an increasing or decreasing temporal trend for that contaminant;\n"
            "(d) a contaminant-specific data-quality limitation that limits interpretation or compliance assessment;\n"
            "(e) the text explicitly says the contaminant is a parameter of interest.\n\n"

            "Very important abstain rules:\n"
            "- Do NOT extract contaminants from summary tables, row entries, or column-based trend listings, even if columns are labeled “significant increasing temporal trends” or “significant decreasing temporal trends.” Only extract when the chunk contains narrative prose explicitly discussing the contaminant as a concern.\n" # made this a bit less strict
            "- Do NOT extract from rows or lists such as 'parameters assessed', 'permitted parameters', 'sampling requirements', or monitoring inventories.\n"
            "- Do NOT extract relative comparisons alone, such as 'highest', 'lower', 'greater than other sites', or 'varied by rock type', unless the text explicitly frames this as elevated/problematic or tied to a guideline/baseline/reference range.\n"
            "- Do NOT flag mentions that only discuss detectability, below detection limit, detection/reporting limits, blanks, holding times, or laboratory handling, unless the text explicitly says this limits interpretation or compliance for a specific contaminant.\n"
            "- Do NOT treat sample contamination examples (e.g. bird faeces, dead birds, overflow, debris) as contaminants.\n"
            "- Do not consider pH, turbidity, dissolved oxygen, bird faeces, dead birds, total organic carbon, dissolved organic carbon as contaminants.\n"
            "- Exclude contaminants explicitly described as low risk / not of concern / not considered further in the receiving environment.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n" # removed other

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            "Mapping rules:\n"
            "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            "- increasing over time => \"increasing trend\".\n"
            "- decreasing over time => \"decreasing trend\".\n"
            "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- If there is no full narrative sentence supporting the concern, return [].\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )



############################## PASS 2 #######################
import dspy

class ExtractChunkMentions1(dspy.Signature):
    """
    Extract contamination mentions from one chunk.

    Inputs:
    - contaminant: target contaminant
    - concern_type: target concern type
    - pdf_name: source pdf name
    - year_hint: report year or known year to help extraction
    - text: chunk text

    Output:
    - mentions_json: JSON array. Return [] if no valid mention.

    For each mention, return:
    - site_name
    - measurement_names
    - year_of_measurement
    - month_of_measurement
    - date_details
    - location_of_concern
    - source_context
    - seasonality
    - seepage_concentration
    - other_concentration
    - notes

    Allowed location_of_concern:
    - tailings
    - waste rock
    - creek or river or lake
    - vegetation
    - seepage
    - pond inlet
    - monitoring well
    - permitted discharge site
    - pit lake
    - animal samples
    - unknown
    - not applicable

    Allowed source_context:
    - downstream of tailings
    - downstream of waste rock
    - downstream of both tailings and waste rock
    - downstream of unspecified mine influence
    - unknown
    - not applicable

    Allowed year_of_measurement:
    - 2000 to 2026
    - several years (specify below)
    - Unknown

    Allowed month_of_measurement:
    - January to December
    - Several months (specify)
    - Unknown

    Allowed seasonality values:
    - concern linked to freshet
    - concern associated with spring
    - concern associated with summer
    - concern associated with fall
    - concern associated with winter
    - existing but unknown seasonality

    Rules:
    - Include full site_name if present, e.g. "Site 306 – Witches Brook ..."
    - Include any associated site name from the chunk.
    - measurement_names should be a list, e.g. ["total molybdenum", "dissolved molybdenum"].
    - If location is unclear, use "unknown".
    - If source context is unclear, use "unknown".
    - If source context does not apply, use "not applicable".
    - If several years are mentioned, use "several years (specify below)" and put the period in date_details.
    - seasonality should be a list.
    - Do not guess missing site identity.
    """
    contaminant = dspy.InputField()
    concern_type = dspy.InputField()
    pdf_name = dspy.InputField()
    year_hint = dspy.InputField()
    text = dspy.InputField()
    mentions_json = dspy.OutputField()


class ExtractChunkMentions2(dspy.Signature):
    contaminant: str = dspy.InputField(
        desc="Target contaminant name for this example, e.g. molybdenum."
    )
    concern_type: str = dspy.InputField(
        desc="Target concern type for this example, e.g. increasing trend, elevated levels, parameter of interest."
    )
    pdf_name: str = dspy.InputField(
        desc="Source PDF name."
    )
    year_hint: str = dspy.InputField(
        desc="Report year or best year hint from metadata, if available."
    )
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract the pass-2 annotation object(s) for the given contaminant and concern_type from this chunk.\n"
            "Return up to 6 objects. Usually return 0 or 1. Return [] if the chunk does not support the target contaminant + concern_type.\n\n"

            "Important scope rules:\n"
            "- Only extract mentions for the provided contaminant.\n"
            "- Only extract mentions matching the provided concern_type.\n"
            "- Do NOT output contaminant or concern_type fields; they are already given as input.\n"
            "- Use only information explicitly supported by the chunk.\n"
            "- If location_of_concern or source_context is unclear, use the allowed value \"unknown\".\n"
            "- If source_context does not apply because the concern is at the source itself, use \"not applicable\".\n\n"

            "Very important abstain rules:\n"
            "- Do NOT invent site identities, site names, months, years, concentrations, seasonality, or source context.\n"
            "- Do NOT infer a specific site from nearby text unless the chunk explicitly ties the target contaminant + concern_type to that site.\n"
            "- Do NOT convert vague area-level statements into site-specific annotations.\n"
            "- If the chunk is only an area-level parameter-of-interest summary with no site, you may still extract, but set site_name to empty string and use unknown where needed.\n"
            "- Do NOT output extra keys.\n\n"

            "Allowed location_of_concern values (use EXACTLY one):\n"
            "- \"tailings\"\n"
            "- \"waste rock\"\n"
            "- \"creek or river or lake\"\n"
            "- \"vegetation\"\n"
            "- \"seepage\"\n"
            "- \"pond inlet\"\n"
            "- \"monitoring well\"\n"
            "- \"permitted discharge site\"\n"
            "- \"pit lake\"\n"
            "- \"animal samples\"\n"
            "- \"unknown\"\n"
            "- \"not applicable\"\n\n"

            "Allowed source_context values (use EXACTLY one):\n"
            "- \"downstream of tailings\"\n"
            "- \"downstream of waste rock\"\n"
            "- \"downstream of both tailings and waste rock\"\n"
            "- \"downstream of unspecified mine influence\"\n"
            "- \"upstream of mine influence / reference site\"\n"
            "- \"unknown\"\n"
            "- \"not applicable\"\n\n"

            "Allowed year_of_measurement values (use EXACTLY one):\n"
            "- \"2000\" to \"2026\"\n"
            "- \"several years (specify below)\"\n"
            "- \"Unknown\"\n\n"

            "Allowed month_of_measurement values (use EXACTLY one):\n"
            "- \"January\", \"February\", \"March\", \"April\", \"May\", \"June\", \"July\", \"August\", \"September\", \"October\", \"November\", \"December\"\n"
            "- \"Several months (specify)\"\n"
            "- \"Unknown\"\n\n"

            "Allowed seasonality values (zero or more from this list):\n"
            "- \"concern linked to freshet\"\n"
            "- \"concern associated with spring\"\n"
            "- \"concern associated with summer\"\n"
            "- \"concern associated with fall\"\n"
            "- \"concern associated with winter\"\n"
            "- \"existing but unknown seasonality\"\n\n"

            "Field rules:\n"
            "- site_name: copy the most complete verbatim site descriptor from the chunk whenever available. Prefer the full literal form, e.g. \"HVC Site 320 (Highmont Creek below Waste Dumps)\" rather than just \"HVC Site 320\". If both a site number and a descriptive name appear together, include both in one verbatim string. If absent, use [].\n" # including as much info for RAG query when location or source context is unknown
            "- measurement_names: list of literal measurement names tied to the contaminant in the chunk, e.g. [\"total molybdenum\"] or [\"dissolved copper\", \"total copper\"]. If absent, use [].\n"
            "- year_of_measurement: use the explicit year if stated; else use year_hint only when clearly appropriate; else \"Unknown\". For trends over a range, use \"several years (specify below)\".\n"
            "- month_of_measurement: use explicit month only; else \"Unknown\". If multiple months are explicit, use \"Several months (specify)\" and put details in date_details.\n"
            "- date_details: use for year ranges, multi-month notes, substitutions like 'June missed, sampled in July', or similar. Else use \"\".\n"
            "- seasonality: output a JSON list. If none, use [].\n"
            "- seepage_concentration: only for a concentration explicitly given for seepage. Else \"\".\n"
            "- other_concentration: any other explicit concentration for the target contaminant. Else \"\".\n"
            "- notes: short note only when needed to explain uncertainty or an important labeling choice. Else \"\".\n\n"

            "Location mapping hints:\n"
            "- inlet / inlet channel => \"pond inlet\"\n"
            "- seepage pond / seepage reclaim pond / saddle dam seepage / tailings seepage => \"seepage\"\n"
            "- tailings pond / TSF water / supernatant => \"tailings\"\n"
            "- waste dump / waste rock dump / rock dump => \"waste rock\"\n"
            "- creek / brook / river / lake => \"creek or river or lake\"\n"
            "- pit / pit lake => \"pit lake\"\n"
            "- monitoring well / MW => \"monitoring well\"\n"
            "- plants / leaves / foliage / soapberry / riparian plants => \"vegetation\"\n"
            "- animal tissue / animal samples => \"animal samples\"\n\n"

            "Schema (exact keys only):\n"
            "[{\n"
            "  \"site_name\": \"<string>\",\n"
            "  \"measurement_names\": [\"<string>\"],\n"
            "  \"year_of_measurement\": \"<allowed value>\",\n"
            "  \"month_of_measurement\": \"<allowed value>\",\n"
            "  \"date_details\": \"<string>\",\n"
            "  \"location_of_concern\": \"<allowed value>\",\n"
            "  \"source_context\": \"<allowed value>\",\n"
            "  \"seasonality\": [\"<allowed value>\"],\n"
            "  \"seepage_concentration\": \"<string>\",\n"
            "  \"other_concentration\": \"<string>\",\n"
            "  \"notes\": \"<string>\"\n"
            "}]\n\n"

            "Rules:\n"
            "- Return only valid JSON.\n"
            "- Use exactly the keys above.\n"
            "- Do not output null. Use \"\", [], \"Unknown\", \"unknown\", or \"not applicable\" as appropriate.\n"
            "- If the chunk does not support the target contaminant + concern_type, return []."
        )
    )


class ClassifySiteFromRAG(dspy.Signature):
    """
    Classify one site using only retrieved background text.

    Inputs:
    - site_name: target site name from first pass
    - year_hint: report year or known year
    - retrieved_text: small RAG context for that site

    Output:
    - result_json: JSON object with:
      - site_name
      - location_of_concern
      - source_context
      - notes

    Allowed location_of_concern:
    - tailings
    - waste rock
    - creek or river or lake
    - vegetation
    - seepage
    - pond inlet
    - monitoring well
    - permitted discharge site
    - pit lake
    - animal samples
    - unknown
    - not applicable

    Allowed source_context:
    - downstream of tailings
    - downstream of waste rock
    - downstream of both tailings and waste rock
    - downstream of unspecified mine influence
    - unknown
    - not applicable

    Rules:
    - Use only retrieved_text.
    - If unclear, return "unknown".
    - Do not guess.
    """
    site_name = dspy.InputField()
    year_hint = dspy.InputField()
    retrieved_text = dspy.InputField()
    result_json = dspy.OutputField()


############ PASS 2 SIGNATURE AFTER FULL LABELLING OF 250 CHUNKS
# manual signature based on pass1 sign6 as inspo
class pass2_signature1(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_name\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick from the following options: dissolved; total; total and dissolved; in tissue/vegetation; in sediment; unknown>\",\n"
            "  \"location_of_concern\": \"<if location of the concern is explicitely given in the chunk, pick from the following options: tailings; waste rock / waste dumps; vegetation; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; plant site / pit site; animal samples; dust/soil; unknown; not applicable>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonylity. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatime from the chunk. include full names>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitely identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

        )
    )

############ PASS 2 SIGNATURE AFTER FULL LABELLING OF 250 CHUNKS
# manual signature based on pass1 sign6 as inspo
class pass2_signature2(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_name\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick from the following options: dissolved; total; total and dissolved; in tissue/vegetation; in sediment; unknown>\",\n"
            "  \"location_of_concern\": \"<if location of the concern is explicitely given in the chunk, pick from the following options: tailings; waste rock / waste dumps; creek or river or lake; vegetation; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; plant site / pit site; animal samples; dust/soil; unknown; not applicable>\",\n"
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonylity. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatime from the chunk. include full names>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitely identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

        )
    )

            # "Rules:\n"

            # "- Do NOT invent limits, locations, or values.\n"
            # "- If none, return []."
            # "- Only extract a detail if the chunk EXPLICITLY states the detail\n"



            # "CRITICAL:\n"
            # "- Avoid generic group terms.\n"
            # "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            # "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            # "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            # "Allowed concern_type values (use EXACTLY one of these strings):\n"
            # "- \"exceedance of guideline or regulatory limit\"\n"
            # "- \"elevated levels\"\n"
            # "- \"increasing trend\"\n"
            # "- \"decreasing trend\"\n"
            # "- \"parameter of interest\"\n"
            # "- \"data-quality limitation\"\n" # removed other

            # "How to use concern_type:\n"
            # "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            # "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            # "Mapping rules:\n"
            # "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            # "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            # "- increasing over time => \"increasing trend\".\n"
            # "- decreasing over time => \"decreasing trend\".\n"
            # "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            # "Schema (exact keys):\n"
            # "[{\n"
            # "  \"contaminant\": \"<string>\",\n"
            # "  \"concern_type\": \"<one allowed value above>\",\n"
            # "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            # "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            # "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            # "  \"confidence\": <number between 0 and 1>\n"
            # "}]\n\n"

            # "Rules:\n"
            # "- Evidence must be verbatim.\n"
            # "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            # "- If there is no full narrative sentence supporting the concern, return [].\n"
            # "- Do NOT invent limits, locations, or values.\n"
            # "- If none, return []."
    #     )
    # )

# manual signature based on pass1 sign6 as inspo
class pass2_signature3(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_type\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick the analytical form from the following options: dissolved; total; total and dissolved; unknown, not applicable>\",\n"
            "  \"sample_medium\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick the sample medium from the following options: sediemnt; animal tissue; vegetation; water; soil/dust; unknown, not applicable>\",\n"
            "  \"environment_or_facilty_location\": \"<if location of the concern (in environment or at facility) is explicitely given in the chunk, pick from the following options: tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown; not applicable>\",\n"
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonylity. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatime from the chunk. include full names>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitely identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": \"<number between 0 and 1>\",\n"
            "  \"evidence \" : \"<short text providing context on the reasoning.>\n"
            "}]\n\n"

        )
    )

# manual signature based on pass1 sign6 as inspo
class pass2_signature4(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_type\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the analytical form from the following options: dissolved; total; total and dissolved; unknown; not applicable>\",\n"
            "  \"sample_medium\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the sample medium from the following options: sediment; animal tissue; vegetation / plant tissue; water; soil / dust; unknown; not applicable>\",\n"
            "  \"environment_or_facility_location\": \"<if location of the concern (in environment or at facility) is explicitly given in the chunk, pick from the following options: tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown / needs RAG; not applicable>\",\n"
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown / needs RAG; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality; unknown; not applicable>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonality. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\",\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatim from the chunk. include full names>\",\n"
            "  \"rag_query_location\": \"<best short query to resolve location/source context with RAG. Prefer descriptive site names plus site code when available. Do not include contaminant unless useful.>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitly identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": \"<number between 0 and 1>\",\n"
            "  \"evidence\" : \"<short text providing context on the reasoning.>\"\n"
            "}]\n\n"

            "Important rules: "
            "Do not use a nearby site heading as evidence unless the contaminant and concern_type are explicitly stated under that exact site. If a broad area-level contaminant list is followed by a specific site heading, keep the broad area as the location in concern_location_name and set environment_or_facility_location to 'unknown / needs RAG'."
            "If only a broad area name or monitoring area is given, do not infer a specific environment/facility class. Use 'unknown / needs RAG' in environment_or_facility_location and source_context."

        )
    )

# manual more edits to be stricter and fix a few typos (adding important rules)
class pass2_signature5(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_type\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the analytical form from the following options: dissolved; total; total and dissolved; unknown; not applicable>\",\n"
            "  \"sample_medium\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the sample medium from the following options: sediment; animal tissue; vegetation / plant tissue; water; soil / dust; unknown; not applicable>\",\n"
            "  \"environment_or_facility_location\": \"<if location of the concern (in environment or at facility) is explicitly given in the chunk, pick from the following options: tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; groundwater / monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown / needs RAG; not applicable>\",\n"  # specify here that "seepage" also includes seepage reclamation pond
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown / needs RAG; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality; unknown; not applicable>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonality. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\",\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatim from the chunk. include full names>\",\n"
            "  \"rag_query_location\": \"<best short query to resolve location/source context with RAG. Use only site names, site codes, area names, and location descriptors explicitly present in the chunk. Prefer the richest location phrase available. Do not include contaminant names, concentration words, trend words, exceedance words, WQG words, or years unless they are part of the location name. If only a site code is present, use only that site code. If no location is present, leave empty.>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitly identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May; June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": <number between 0 and 1>,\n"
            "  \"context\" : \"<short text providing context on the reasoning.>\"\n"
            "}]\n\n"

            "Important rules: "
            "Do not use a nearby site heading as evidence unless the contaminant and concern_type are explicitly stated under that exact site. If a broad area-level contaminant list is followed by a specific site heading, keep the broad area as the location in concern_location_name and set environment_or_facility_location to 'unknown / needs RAG'."
            "If only a broad area name or monitoring area is given, do not infer a specific environment/facility class. Use 'unknown / needs RAG' in environment_or_facility_location and source_context."
            "Do not assign a location or other concern details from a heading, area, or site that appears after the sentence containing the requested contaminant and concern_type, unless the same contaminant and concern_type are repeated under that heading.\n"
            "Use source_context = 'near mine influence' only when the chunk explicitly says near the mine, close to the active mine boundary, mine-influenced, affected by mine influence, or compares near-mine and away/reference locations. Do not use 'near mine influence' just because the sample is from a mine facility.\n"
            "Use exactly the schema keys and exactly one of the allowed class values for categorical fields. Do not invent, combine, or modify class values.\n"
        )
    )

# 7/2/2026 - after adding the new categories and splitting some. and after relabeling accordingly
class pass2_signature5(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_type\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the analytical form from the following options: dissolved; total; total and dissolved; unknown; not applicable>\",\n"
            "  \"sample_medium\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the sample medium from the following options: sediment; animal tissue; vegetation / plant tissue; water; soil / dust; unknown; not applicable>\",\n"
            "  \"environment_or_facility_location\": \"<if location of the concern (in environment or at facility) is explicitly given in the chunk, pick from the following options: tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; groundwater / monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown / needs RAG; not applicable>\",\n"  # specify here that "seepage" also includes seepage reclamation pond
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown / needs RAG; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality; unknown; not applicable>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonality. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\",\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatim from the chunk. include full names>\",\n"
            "  \"rag_query_location\": \"<best short query to resolve location/source context with RAG. Use only site names, site codes, area names, and location descriptors explicitly present in the chunk. Prefer the richest location phrase available. Do not include contaminant names, concentration words, trend words, exceedance words, WQG words, or years unless they are part of the location name. If only a site code is present, use only that site code. If no location is present, leave empty.>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitly identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May; June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": <number between 0 and 1>,\n"
            "  \"context\" : \"<short text providing context on the reasoning.>\"\n"
            "}]\n\n"

            "Important rules: "
            "Do not use a nearby site heading as evidence unless the contaminant and concern_type are explicitly stated under that exact site. If a broad area-level contaminant list is followed by a specific site heading, keep the broad area as the location in concern_location_name and set environment_or_facility_location to 'unknown / needs RAG'."
            "If only a broad area name or monitoring area is given, do not infer a specific environment/facility class. Use 'unknown / needs RAG' in environment_or_facility_location and source_context."
            "Do not assign a location or other concern details from a heading, area, or site that appears after the sentence containing the requested contaminant and concern_type, unless the same contaminant and concern_type are repeated under that heading.\n"
            "Use source_context = 'near mine influence' only when the chunk explicitly says near the mine, close to the active mine boundary, mine-influenced, affected by mine influence, or compares near-mine and away/reference locations. Do not use 'near mine influence' just because the sample is from a mine facility.\n"
            "Use exactly the schema keys and exactly one of the allowed class values for categorical fields. Do not invent, combine, or modify class values.\n"
        )
    )



######################### PASS 3 #########################

# pass 3a
class OreThroughput(dspy.Signature):
    """Detect and extract ore throughput, mill throughput, processing rate, ore to mill, or mine production plan if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value: str = dspy.OutputField(desc="Ore throughput, mill throughput, processing rate, ore to mill, or mine production plan value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., mill throughput, processing rate, ore to mill ratio, ore production plan)")
    location: str = dspy.OutputField(desc="Mine, site, pit, plant, area, or named location that the value applies to. Return empty string if not explicitly stated.")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the throughput value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")


# pass 3b
class StripRatio(dspy.Signature):
    """Detect and extract stripping ratio or waste rock production if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value: str = dspy.OutputField(desc="Detect and extract stripping ratio or waste rock production value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., stripping ratio, waste rock production)")
    location: str = dspy.OutputField(desc="Mine, site, pit, plant, area, or named location that the value applies to. Return empty string if not explicitly stated.")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the stripping ratio or waste rock production value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")

# pass 3f
class TailingsProduction(dspy.Signature):
    """Detect and extract tailings ratio, tailings-to-ore ratio, tailings production factor, or tailings production if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value: str = dspy.OutputField(desc="Tailings ratio, tailings-to-ore ratio, tailings production factor, or tailings production value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., tailings ratio, tailings-to-ore ratio, tailings production factor, annual tailings production, total tailings production)")
    location: str = dspy.OutputField(desc="Mine, site, pit, plant, tailings facility, area, or named location that the value applies to. Return empty string if not explicitly stated.")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the tailings ratio, production factor, or tailings production value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")