import { useEffect, useRef, useState } from "react";
import { getImprovement, buildImprovedContent } from "./reviewContent";
import "./App.css";
import bathelLogo from "./assets/bathel.png";
import challengeLogo from "./assets/ai-challenge.png";

function Icon({ name, size = 18 }) {
  const paths = {
    book: <><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" /><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2Z" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    alert: <><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4M12 17h.01" /></>,
    chevron: <path d="m9 18 6-6-6-6" />,
    copy: <><rect width="14" height="14" x="8" y="8" rx="2" /><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" /></>,
    file: <><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z" /><polyline points="14 2 14 8 20 8" /><path d="M8 13h8M8 17h6" /></>,
    info: <><circle cx="12" cy="12" r="10" /><path d="M12 16v-4M12 8h.01" /></>,
    link: <><path d="M10 13a5 5 0 0 0 7.5.5l2-2a5 5 0 0 0-7.07-7.07l-1.15 1.15" /><path d="M14 11a5 5 0 0 0-7.5-.5l-2 2a5 5 0 0 0 7.07 7.07l1.15-1.15" /></>,
    review: <><path d="M20 6 9 17l-5-5" /><path d="M16 19H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h8" /></>,
    search: <><circle cx="11" cy="11" r="8" /><path d="m21 21-4.35-4.35" /></>,
    sparkle: <><path d="m12 3-1.4 3.6L7 8l3.6 1.4L12 13l1.4-3.6L17 8l-3.6-1.4L12 3Z" /><path d="m5 14-.8 2.2L2 17l2.2.8L5 20l.8-2.2L8 17l-2.2-.8L5 14Z" /></>,
  };

  return (
    <svg
      aria-hidden="true"
      fill="none"
      height={size}
      viewBox="0 0 24 24"
      width={size}
    >
      <g stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8">
        {paths[name]}
      </g>
    </svg>
  );
}

function BrandMark({ size = 44 }) {
  return (
    <svg
      aria-hidden="true"
      className="brand-symbol"
      fill="none"
      height={size}
      viewBox="0 0 44 44"
      width={size}
    >
      <path d="M9 11h8.5c3 0 5.5 2.5 5.5 5.5v11c0 3 2.5 5.5 5.5 5.5H35" />
      <path d="M9 33h6.5c3 0 5.5-2.5 5.5-5.5v-11c0-3 2.5-5.5 5.5-5.5H35" />
      <circle cx="8" cy="11" r="3" />
      <circle cx="8" cy="33" r="3" />
      <rect height="6" rx="2" transform="rotate(45 36 8)" width="6" x="33" y="5" />
      <circle cx="36" cy="33" r="3" />
    </svg>
  );
}

const statusData = {
  supported: { label: "مدعوم", icon: "check" },
  partially_supported: { label: "مدعوم جزئيًا", icon: "link" },
  needs_context: { label: "يحتاج إلى سياق", icon: "info" },
  needs_review: { label: "يحتاج إلى مراجعة", icon: "alert" },
};

function StatusBadge({ status }) {
  const item = statusData[status];
  return (
    <span className={`status status--${status}`}>
      <Icon name={item.icon} size={15} />
      {item.label}
    </span>
  );
}

function AppHeader() {
  return (
    <header className="app-header">
      <div className="header-inner">
        <div className="brand" aria-label="سند الدلالة">
          <span className="brand-mark"><BrandMark size={31} /></span>
          <span>
            <strong>سند الدلالة</strong>
            <small>من المعلومة إلى الدليل</small>
          </span>
        </div>

        <div className="institutional-affiliation" aria-label="الجهات والشركاء">
          <div className="partner-logos">
            <span className="logo-frame logo-frame--challenge">
              <img src={challengeLogo} alt="تحدي الذكاء الاصطناعي في خدمة المحتوى الإسلامي" />
            </span>
            <span className="logo-divider" aria-hidden="true" />
            <span className="logo-frame logo-frame--bathel">
              <img src={bathelLogo} alt="باذل" />
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}

// Matches MAX_TEXT_LENGTH in main.py.
const MAX_TEXT_LENGTH = 3000;

function InputSection({ onAnalyze, onEdit, analyzing, currentStep }) {
  const [value, setValue] = useState("");
  const updateValue = (nextValue) => {
    setValue(nextValue);
    onEdit();
  };

  const analyze = (event) => {
    event.preventDefault();
    if (!value.trim()) return;
    onAnalyze(value);
  };

  return (
    <section className="hero">
      <div className="hero-grid">
        <div className="hero-intro">
          <div className="eyebrow"><span className="eyebrow-node" /> مراجعة مدعومة بالدليل</div>
          <h1>راجع المحتوى التعريفي بالإسلام<br /><span>بدليل قابل للتتبع</span></h1>
          <p className="hero-copy">
            يساعد سند الدلالة المعرّفين بالإسلام على مراجعة المحتوى، وربط المعلومات الجوهرية بالمصادر المعتمدة، وبيان مدى دعم الأدلة لها، واقتراح التحسينات عند الحاجة.
          </p>
        </div>

        <div className="evidence-visual" aria-label="مسار بصري من النص إلى الدليل والمصدر">
          <div className="visual-grid" />
          <div className="visual-caption"><BrandMark size={19} /> مسار الدليل</div>
          <div className="document-sheet">
            <div className="document-head">
              <span><Icon name="file" size={14} /> النص</span>
              <small>محتوى قيد المراجعة</small>
            </div>
            <div className="text-fragment text-fragment--wide" />
            <div className="text-fragment text-fragment--medium" />
            <p><mark>الرفق في الخطاب الدعوي</mark> يساعد على إيصال الرسالة بأسلوب حسن.</p>
            <div className="text-fragment text-fragment--short" />
            <span className="document-index">٠١</span>
          </div>

          <svg className="evidence-path" viewBox="0 0 560 330" aria-hidden="true">
            <path d="M414 160 C355 160 368 84 302 84 S250 198 188 198 S146 262 88 262" />
            <path className="evidence-path-glow" d="M414 160 C355 160 368 84 302 84 S250 198 188 198 S146 262 88 262" />
          </svg>

          <div className="path-node path-node--one"><span /> معلومة جوهرية</div>
          <div className="path-node path-node--two"><span /> دليل مطابق</div>
          <div className="path-node path-node--three"><span /> مصدر معتمد</div>

          <div className="evidence-snippet">
            <span className="snippet-label"><Icon name="book" size={14} /> الدليل</span>
            <p>الرفق وحسن اختيار الألفاظ…</p>
            <small>دليل آداب الدعوة</small>
          </div>

          <div className="visual-verdict">
            <span className="verdict-check"><Icon name="check" size={17} /></span>
            <span><small>التقييم</small><strong>مدعوم بدليل مباشر</strong></span>
          </div>
        </div>
      </div>

      <form className="editor-shell" onSubmit={analyze}>
        <div className="editor-label">
          <h2><span className="editor-node"><Icon name="file" size={16} /></span> راجع محتواك</h2>
          <div className="editor-actions">
            {value && (
              <button className="text-button text-button--muted" onClick={() => updateValue("")} type="button">
                مسح النص
              </button>
            )}
          </div>
        </div>
        <FlowSteps currentStep={currentStep} />
        <p id="editor-description" className="editor-description">اكتب سؤالًا أو معلومة تريد التحقق منها، أو ألصق نصًا كاملًا عن الإسلام مثل كلمة أو مقال أو منشور. سنستخرج المعلومات القابلة للتحقق، ونعرض لكل منها تقييمًا وسببه مع الدليل ومصدره، وتصحيحًا مقترحًا عندما يدعمه الدليل. تختار ما تعتمده، ثم تنسخ النص المحسّن كاملًا.</p>
        <label className="content-label" htmlFor="content">المحتوى الأصلي</label>
        <textarea
          id="content"
          aria-describedby="editor-description"
          onChange={(event) => updateValue(event.target.value)}
          maxLength={MAX_TEXT_LENGTH}
          placeholder="مثال: صحيح أن صلاة الجماعة أفضل من صلاة الفرد بسبع وعشرين درجة؟ أو ألصق نصك كاملًا هنا..."
          value={value}
        />
        <div className="editor-footer">
          <div className="editor-help">
            <span>{value.length.toLocaleString("ar-SA")} / {MAX_TEXT_LENGTH.toLocaleString("ar-SA")} حرف</span>
            <i />
            <span>لأفضل نتيجة، أدخل فقرة واضحة ومكتملة.</span>
          </div>
          <button className="primary-button" disabled={!value.trim() || analyzing} type="submit">
            <BrandMark size={23} />
            {analyzing ? "جارٍ تحليل المحتوى…" : "تحليل المحتوى"}
          </button>
        </div>
      </form>

    </section>
  );
}

const journeySteps = ["إدخال النص", "مراجعة المعلومات", "اختيار التعديلات", "النص المحسّن"];

function FlowSteps({ currentStep }) {
  return <ol className="journey" aria-label="مراحل المراجعة">{journeySteps.map((title, index) => (
    <li key={title} data-state={index < currentStep ? "done" : index === currentStep ? "current" : "pending"} aria-current={index === currentStep ? "step" : undefined}>
      <span aria-hidden="true">{index < currentStep ? <Icon name="check" size={16} /> : (index + 1).toLocaleString("ar-SA")}</span><strong>{title}</strong>
    </li>
  ))}</ol>;
}

// A readable message card that scrolls itself into view, since it appears below the form.
function Notice({ tone, role, className = "", children }) {
  const root = useRef(null);
  useEffect(() => { root.current?.scrollIntoView({ block: "center", behavior: "smooth" }); }, []);
  return <p ref={root} className={`notice notice--${tone} ${className}`} role={role}>
    <Icon name="info" size={20} /><span>{children}</span>
  </p>;
}

const analysisSteps = ["تحديد المعلومات الجوهرية", "ربط المعلومات بالأدلة والمصادر", "إعداد التقييم والتحسينات المقترحة"];

function AnalysisProgress({ text, stage, onCancel }) {
  const root = useRef(null);
  useEffect(() => { root.current?.focus(); }, []);
  return <section className="analysis-progress" ref={root} tabIndex={-1} aria-labelledby="analysis-heading">
    <div><span className="section-kicker">تحليل المحتوى</span><h2 id="analysis-heading">جارٍ إعداد المراجعة</h2>
      <p>قد يستغرق التحليل دقيقة تقريبًا. لن يُعتمد أي تعديل دون قرارك.</p>
      <ol className="analysis-stage-list">{analysisSteps.map((title, index) => <li key={title} data-state={index < stage ? "done" : index === stage ? "current" : "pending"}><span aria-hidden="true">{index < stage ? <Icon name="check" size={16} /> : (index + 1).toLocaleString("ar-SA")}</span>{title}</li>)}</ol>
      <p role="status" className="sr-only">{analysisSteps[stage]}</p>
      <button className="secondary-button" type="button" onClick={onCancel}>إلغاء التحليل</button>
    </div>
    <div className="analysis-preview"><span className="detail-label">نصك</span><p>{text}</p></div>
  </section>;
}

function AdditionalEvidence({ evidence }) {
  const [expanded, setExpanded] = useState(false);
  if (!evidence?.length) return null;
  return <div className="additional-evidence">
    <button className="secondary-button" type="button" aria-expanded={expanded} aria-controls="additional-evidence-list" onClick={() => setExpanded((value) => !value)}>
      {expanded ? "إخفاء الأدلة الإضافية" : "عرض أدلة إضافية"}
    </button>
    {expanded && <div className="additional-evidence-list" id="additional-evidence-list">
      <p className="final-help">أدلة أخرى وجدناها في المصادر؛ التقييم أعلاه مبني على الدليل الأول فقط.</p>
      {evidence.map((item, index) => {
        const sourceName = item.source_name.trim();
        const displayName = sourceName === "HadeethEnc" ? "موسوعة الأحاديث النبوية – HadeethEnc" : sourceName === "Dorar.net" ? "الدرر السنية" : sourceName;
        return <div className="additional-evidence-card" key={index}>
          <blockquote>{item.evidence}</blockquote>
          <div className="citation-copy"><strong>{displayName}</strong>{item.source_location.trim() && <small className="citation-location">{item.source_location}</small>}</div>
        </div>;
      })}
    </div>}
  </div>;
}

function ResultsWorkspace({ claims, originalContent, onFinalChange }) {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [decisions, setDecisions] = useState({});
  const [finalContent, setFinalContent] = useState(null);
  const resultsHeading = useRef(null);
  const detail = useRef(null);
  useEffect(() => { resultsHeading.current?.focus(); }, []);
  const selectPoint = (index) => {
    setSelectedIndex(index);
    if (window.matchMedia("(max-width: 820px)").matches) detail.current?.scrollIntoView({ block: "start" });
  };
  const selected = claims[selectedIndex];
  const displayedSourceName = selected.source_name.split("\n").map((name) => (
    name.trim() === "HadeethEnc" ? name.replace("HadeethEnc", "موسوعة الأحاديث النبوية – HadeethEnc") : name
  )).join("\n");
  const improvement = getImprovement(selected);
  const replaceable = Boolean(selected.replace_target);
  const decision = decisions[selectedIndex];
  const setDecision = (value) => {
    setDecisions((current) => ({ ...current, [selectedIndex]: value }));
    setFinalContent(null);
    onFinalChange(false);
  };

  return (
    <section className="results-section" id="results">
      <div className="section-heading">
        <div>
          <span className="section-kicker">نتائج التحليل</span>
          <h2 ref={resultsHeading} tabIndex={-1}>نتيجة المراجعة</h2>
          <p>استخرجنا من نصك المعلومات التي يمكن التحقق منها، وقارنّا كل معلومة بأقرب دليل وجدناه في المصادر.</p>
        </div>
        <div className="summary-badge"><Icon name="check" size={18} /> اكتمل التحليل</div>
      </div>

      <details className="original-context"><summary>عرض المحتوى الأصلي كاملًا</summary><p>{originalContent}</p></details>
      <div className="workspace">
        <aside className="claims-panel">
          <div className="panel-title">
            <div>
              <span>المعلومات التي تمت مراجعتها</span>
              <small>اختر معلومة لعرض دليلها ونتيجة المراجعة</small>
            </div>
            <b>{claims.length.toLocaleString("ar-SA")}</b>
          </div>
          <div className="claims-list">
            {claims.map((claim, index) => (
              <button
                className={`claim-card ${selectedIndex === index ? "is-selected" : ""}`}
                key={index}
                onClick={() => selectPoint(index)}
                aria-pressed={selectedIndex === index}
                aria-controls="claim-detail"
                type="button"
              >
                <span className="claim-number" aria-label={`المعلومة ${index + 1}`}>{(index + 1).toLocaleString("ar-SA")}</span>
                <span className="claim-content">
                  <StatusBadge status={claim.status} />
                  {claim.kind !== "statement" && <small className="claim-kind">{kindLabels[claim.kind]}</small>}
                  <strong>{claim.claim}</strong>
                  {decisions[index] && <small className="point-decision">{decisionLabels[decisions[index]]}</small>}
                </span>
                <Icon name="chevron" size={18} />
              </button>
            ))}
          </div>
          <div className="claims-legend">
            <Icon name="info" size={17} />
            <span>التقييم آلي ومساعد فقط. اقرأ الدليل وقرّر ما تعتمده لكل معلومة.</span>
          </div>
        </aside>

        <article ref={detail} className="evidence-panel" id="claim-detail" aria-labelledby="claim-heading">
          <div className="evidence-header">
            <div>
              {selected.kind !== "statement" && <span className="claim-label">المعلومة المطلوب التحقق منها</span>}
              <h3 id="claim-heading">{selected.claim}</h3>
            </div>
            <div className="support-state">
              <small>التقييم</small>
              <StatusBadge status={selected.status} />
            </div>
          </div>

          <div className="comparison-grid">
            <div className="comparison-card comparison-card--claim">
              <span className="comparison-title"><Icon name="file" size={18} /> {selected.kind === "question" ? "سؤالك كما كتبته" : "ما كتبته"}</span>
              <p>«{selected.original_text}»</p>
            </div>
            <div className="comparison-link" aria-hidden="true">
              <span />
              <Icon name="chevron" size={16} />
              <span />
            </div>
            <div className="comparison-card comparison-card--source">
              <span className="comparison-title"><Icon name="book" size={18} /> الدليل من المصدر</span>
              {selected.evidence.trim()
                ? <blockquote>{selected.evidence.replace(/^مقطع تجريبي:\s*/, "")}</blockquote>
                : <p className="no-evidence">لم يُعثر في المصادر المتاحة على دليل كافٍ لهذه المعلومة، لذلك لا يمكن تأكيدها أو تصحيحها آليًا.</p>}
            </div>
          </div>

          {selected.evidence.trim() && <div className="citation">
            <div className="citation-icon"><Icon name="book" size={22} /></div>
            <div className="citation-copy">
              <span>المصدر</span>
              <strong>{selected.source_name === "Dorar.net" ? "الدرر السنية" : displayedSourceName.replace(/\s*\(مصدر تجريبي\)/g, "")}</strong>
              {selected.source_location.trim() && <small className="citation-location">{selected.source_location}</small>}
            </div>
          </div>}

          <AdditionalEvidence key={selectedIndex} evidence={selected.additional_evidence} />

          <div className={`reason-box assessment-${selected.status}`}>
            <div className="assessment-heading"><span className="detail-label">التقييم</span><StatusBadge status={selected.status} /></div>
            <span className="detail-label"><Icon name="search" size={17} /> سبب التقييم</span>
            <p>{selected.reason.replaceAll("الادعاء", "المعلومة")}</p>
          </div>

          <div className="suggestion-box">
            <div>
              <span className="detail-label"><Icon name="sparkle" size={17} /> {improvement && !replaceable ? "ما يذكره الدليل" : "التحسين المقترح"}</span>
              <p>{improvement || (selected.status === "supported"
                ? "لا يحتاج إلى تعديل"
                : !selected.evidence.trim()
                  ? "لا يوجد تصحيح مقترح لأننا لم نجد دليلًا على هذه المعلومة في المصادر المتاحة."
                : selected.status === "needs_review"
                  ? "لم يُقترح تصحيح لأن الدليل المسترجع لا يكفي لإثباته. راجع المعلومة والدليل قبل اتخاذ القرار."
                  : "لم يُقترح تعديل تلقائي لهذه المعلومة.")}</p>
              {improvement && !replaceable && <p className="final-help">{selected.kind === "question"
                ? "لم نضع هذه الصياغة في نصك لأنك كتبت المعلومة على صورة سؤال؛ يمكنك الاستفادة منها في الإجابة."
                : "لم نضع هذه الصياغة في نصك لأننا لم نحدد بدقة الجزء الذي يمكن استبداله."}</p>}
            </div>
            {improvement && replaceable && <button className="secondary-button" type="button" aria-pressed={decision === "improved"} onClick={() => setDecision("improved")}>{decision === "improved" ? "تم اعتماد التحسين" : "اعتماد التحسين"}</button>}
          </div>

          <div className="review-decision">
            <div className="review-copy">
              <span className="detail-label">قرارك</span>
              <p>التقييم آلي ومساعد فقط، والقرار لك.</p>
              <p role="status">{decision ? `قرارك: ${decisionLabels[decision]}` : "لم يُتخذ قرار بعد"}</p>
            </div>
            <div className="decision-actions" role="group" aria-label="قرارك للمعلومة المحددة">
              {/* Accepting the suggestion lives under the suggestion itself, so it is not repeated here. */}
              {Object.entries(decisionLabels).filter(([value]) => value !== "improved").map(([value, label]) => (
                <button key={value} className={`decision-button decision-button--${value === "specialist" ? "specialist" : "review"}`} type="button" aria-pressed={decision === value} onClick={() => setDecision(value)}>{label}</button>
              ))}
            </div>
            <div className="review-navigation">
              <button className="review-text-button" disabled={!decision} type="button" onClick={() => { setDecisions((current) => { const next = { ...current }; delete next[selectedIndex]; return next; }); setFinalContent(null); onFinalChange(false); }}>التراجع عن القرار</button>
              {selectedIndex < claims.length - 1 && <button className="review-text-button" type="button" onClick={() => selectPoint(selectedIndex + 1)}>المعلومة التالية ←</button>}
            </div>
          </div>
        </article>
      </div>
      <div className="final-step-actions">
        <p>اعتمد التحسينات التي تريدها، ثم اعرض نصك كاملًا بعد التعديل لتنسخه.</p>
        <button className="primary-button" type="button" onClick={() => { setFinalContent(buildImprovedContent(originalContent, claims, decisions)); onFinalChange(true); }}>عرض النص المحسّن</button>
      </div>
      {finalContent && <FinalReview key={JSON.stringify(finalContent)} originalContent={originalContent} content={finalContent} onBack={() => { onFinalChange(false); setFinalContent(null); document.getElementById("results")?.scrollIntoView({ block: "start" }); }} />}
    </section>
  );
}

const kindLabels = { question: "سؤالك", reported: "كلام منقول" };

const decisionLabels = { original: "إبقاء النص كما هو", improved: "اعتماد التحسين", specialist: "سأراجعها مع مختص" };

function FinalReview({ originalContent, content, onBack }) {
  const [copyMessage, setCopyMessage] = useState("");
  const finalHeading = useRef(null);
  useEffect(() => { finalHeading.current?.focus(); }, []);
  async function copyText() {
    try {
      if (!navigator.clipboard) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText(content.text);
      setCopyMessage("تم نسخ النص");
    } catch {
      setCopyMessage("تعذّر النسخ التلقائي. يمكنك تحديد النص ونسخه يدويًا.");
    }
  }
  return (
    <section className="final-review" aria-labelledby="final-heading">
      <div className="section-heading"><div><span className="section-kicker">النص المحسّن</span><h2 ref={finalHeading} tabIndex={-1} id="final-heading">نصك بعد التعديلات</h2><p>هذا نصك كاملًا، وفيه التحسينات التي اعتمدتها فقط؛ وبقية النص كما كتبته.</p></div></div>
      <div className="final-comparison">
        <div><h3>نصك الأصلي</h3><p className="full-content">{originalContent}</p></div>
        <div><h3>النص المحسّن</h3><p className="full-content">{content.parts.map((part, index) => part.changed ? <mark key={index}>{part.text}</mark> : <span key={index}>{part.text}</span>)}</p></div>
      </div>
      <p className="final-help">{content.applied > 0 ? "الأجزاء المظللة هي التحسينات التي اعتمدتها." : "لم تعتمد أي تحسين، فالنص كما كتبته."}</p>
      {content.unmatched > 0 && <p className="final-help">لم نجد موضع {content.unmatched.toLocaleString("ar-SA")} من التحسينات التي اعتمدتها في نصك، فلم نُدرجها. أضفها يدويًا إن أردت.</p>}
      <div className="final-actions">
        <button className="primary-button" type="button" onClick={copyText}><Icon name="copy" /> نسخ النص كاملًا</button>
        <button className="secondary-button" type="button" onClick={onBack}>العودة إلى النتائج</button>
      </div>
      <p role="status" className="final-help">{copyMessage}</p>
    </section>
  );
}

export default function App() {
  const [claims, setClaims] = useState([]);
  const [originalContent, setOriginalContent] = useState("");
  const [analysisVersion, setAnalysisVersion] = useState(0);
  const [pendingText, setPendingText] = useState(null);
  const [analysisStage, setAnalysisStage] = useState(0);
  const [showFinal, setShowFinal] = useState(false);
  const [analysisError, setAnalysisError] = useState("");
  const [analysisComplete, setAnalysisComplete] = useState(false);
  const [clarifications, setClarifications] = useState([]);
  useEffect(() => {
    if (pendingText === null) return;
    const controller = new AbortController();
    let active = true;

    async function analyze() {
      try {
        setAnalysisStage(1);
        const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8002").replace(/\/+$/, "");
        const response = await fetch(`${apiBaseUrl}/analyze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: pendingText }),
          signal: controller.signal,
        });
        if (!response.ok) {
          const error = new Error(`Analysis failed: HTTP ${response.status}`);
          error.status = response.status;
          throw error;
        }
        setAnalysisStage(2);
        const data = await response.json();
        if (!Array.isArray(data?.claims)) throw new Error("Invalid analysis response");
        const adaptedClaims = data.claims.map((claim) => {
          if (!claim || typeof claim.claim !== "string") {
            throw new Error("Invalid claim in analysis response");
          }
          const evidence = Array.isArray(claim.evidence) ? claim.evidence : [];
          const evidenceText = (field) => evidence
            .map((entry) => typeof entry?.[field] === "string" ? entry[field] : "")
            .join("\n\n");
          const originalText = typeof claim.original_text === "string" && claim.original_text ? claim.original_text : claim.claim;
          return {
            ...claim,
            // Optional fields default to a plain statement written exactly as the claim.
            original_text: originalText,
            kind: claim.kind === "question" || claim.kind === "reported" ? claim.kind : "statement",
            replace_target: Object.hasOwn(claim, "replace_target")
              ? (typeof claim.replace_target === "string" && claim.replace_target ? claim.replace_target : null)
              : originalText,
            status: Object.hasOwn(statusData, claim.status) ? claim.status : "needs_review",
            evidence: evidenceText("evidence"),
            source_name: evidenceText("source_name"),
            source_location: evidenceText("source_location"),
            additional_evidence: Array.isArray(claim.additional_evidence)
              ? claim.additional_evidence.filter((entry) => entry && typeof entry.evidence === "string" && entry.evidence.trim()
                && typeof entry.source_name === "string" && typeof entry.source_location === "string") : [],
            reason: typeof claim.reason === "string" ? claim.reason : "",
            suggestion: typeof claim.suggestion === "string" ? claim.suggestion : "",
          };
        });
        if (!active) return;
        setOriginalContent(pendingText);
        setClaims(adaptedClaims);
        setClarifications(Array.isArray(data.clarifications)
          ? data.clarifications.filter((entry) => entry && typeof entry.question === "string" && entry.question.trim()) : []);
        setAnalysisComplete(true);
        setAnalysisVersion((version) => version + 1);
      } catch (error) {
        if (active && error.name !== "AbortError") {
          setAnalysisError(error.status === 503 || error.status === 429
            ? "خدمة التحليل مشغولة حاليًا. نصك ما زال في المربع أعلاه؛ انتظر دقيقة ثم اضغط «تحليل المحتوى» مرة أخرى."
            : error.status === 422
              ? "تعذّر قبول النص. تأكد أنه لا يتجاوز ٣٬٠٠٠ حرف ثم حاول مرة أخرى."
              : "تعذّر الوصول إلى خدمة التحليل. نصك ما زال في المربع أعلاه؛ تحقّق من اتصالك ثم اضغط «تحليل المحتوى» مرة أخرى.");
        }
      } finally {
        if (active) setPendingText(null);
      }
    }

    analyze();
    return () => {
      active = false;
      controller.abort();
    };
  }, [pendingText]);

  return (
    <div className="app" dir="rtl">
      <AppHeader />
      <div className="page-glow page-glow--one" />
      <div className="page-glow page-glow--two" />
      <main className="container" id="main-content">
        <InputSection analyzing={pendingText !== null} currentStep={showFinal ? 3 : claims.length ? 2 : pendingText !== null ? 1 : 0} onEdit={() => { setAnalysisComplete(false); setAnalysisError(""); setClaims([]); setClarifications([]); setPendingText(null); setShowFinal(false); }} onAnalyze={(value) => {
          setAnalysisComplete(false);
          setAnalysisError("");
          setClaims([]);
          setClarifications([]);
          setShowFinal(false);
          setAnalysisStage(0);
          setPendingText(value);
        }} />
        {analysisError && <Notice tone="error" role="alert">{analysisError}</Notice>}
        {analysisComplete && pendingText === null && clarifications.length > 0 && <Notice tone="info" role="status" className="clarification-help">
          <strong>نحتاج توضيحًا لنراجع سؤالك:</strong>
          {clarifications.map((entry, index) => <span className="clarification" key={index}>
            {entry.original_text && <q>{entry.original_text}</q>} {entry.question}
          </span>)}
          <span className="clarification">عدّل النص في المربع أعلاه ثم اضغط «تحليل المحتوى» مرة أخرى.</span>
        </Notice>}
        {analysisComplete && pendingText === null && claims.length === 0 && clarifications.length === 0 && <Notice tone="info" role="status" className="empty-input-help">
          <strong>أهلًا بك!</strong> لم نجد في النص معلومة محددة نراجعها بعد. اكتب المعلومة التي تريد التحقق منها أو اسأل عنها، أو ألصق نصًا يتضمن حديثًا أو حكمًا أو معلومة تاريخية، ثم اضغط «تحليل المحتوى».
          <span className="clarification">مثال: «هل صحيح أن صلاة الجماعة أفضل من صلاة الفرد بسبع وعشرين درجة؟»</span>
        </Notice>}
        {pendingText !== null && <AnalysisProgress text={pendingText} stage={analysisStage} onCancel={() => setPendingText(null)} />}
        <p className="sr-only" role="status">{claims.length > 0 ? `اكتمل التحليل والنتائج جاهزة.` : ""}</p>
        {claims.length > 0 && <ResultsWorkspace key={analysisVersion} claims={claims} originalContent={originalContent} onFinalChange={setShowFinal} />}
      </main>
      <footer id="about">
        <span className="footer-brand"><BrandMark size={22} /> سند الدلالة</span>
        <span>أداة مساندة لمراجعة المحتوى التعريفي بالإسلام</span>
        <span>المصادر المعتمدة فقط</span>
      </footer>
    </div>
  );
}

