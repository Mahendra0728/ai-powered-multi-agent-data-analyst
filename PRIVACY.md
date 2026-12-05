# Privacy controls

All outbound AI rule prompts now use local column aliases (`C001`, etc.) and
only data type, counts, and locally detected issue descriptions. Raw rows,
sample values, personal names, job-role values, and actual category values are
not sent to the external AI provider. Case/whitespace category normalization is
computed locally. Report and chart insights are generated locally because their
source tables can contain value-level data.

Gemini responses are no longer written to a shared disk cache. HTML reports use
a cryptographically random Streamlit session directory to avoid cross-session
path reuse. Uploaded data, database credentials, dashboards, and generated
reports remain local to the host/session, subject to Streamlit deployment and
filesystem permissions.

Residual risk: the provider receives dataset row/column counts, column data
types, unique and missing-value counts, duplicate/formatting issue labels, and
opaque aliases. These aggregates can still be sensitive for very small or
unusual datasets. The configured 500 MB Streamlit upload limit is not a memory
guarantee; host RAM, reverse-proxy, and spreadsheet parsing limits still apply.
