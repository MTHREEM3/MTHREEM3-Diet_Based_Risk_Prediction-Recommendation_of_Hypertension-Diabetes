/* ==========================================================================
   Diet Risk Predictor — front-end logic (vanilla JS, no build step)
   Auth + history (MySQL) · English/Burmese · personalised recommendations
   ========================================================================== */
(() => {
  "use strict";

  const TOKEN_KEY = "diet-risk-token";
  const LANG_KEY = "diet-risk-lang";

  /* ── i18n ─────────────────────────────────────────────────────────────── */
  const I18N = {
    en: {
      "brand.sub": "NHANES · Burmese cuisine aware",
      "nav.docs": "API docs",
      "nav.signin": "Sign in",
      "nav.history": "History",
      "nav.signout": "Sign out",
      "status.connecting": "Connecting…",
      "status.ready": "{n} model(s) ready · {device}",
      "hero.eyebrow": "Screening prototype",
      "hero.title": "Understand how a week of eating<br />shapes diabetes &amp; hypertension risk.",
      "hero.copy": "Log a week of Burmese meals or type a typical day's nutrients. The model compares your pattern with an average diet and explains the strongest drivers.",
      "hero.noteStrong": "Not a diagnosis.",
      "hero.noteText": " A positive screen means a blood-sugar (HbA1c) or blood-pressure check is worthwhile. Always confirm with a clinician.",
      "input.title": "Your information",
      "tab.meal": "Meal log",
      "tab.nutrients": "Nutrients",
      "demo.title": "Demographics",
      "demo.hint": "Required unless marked optional",
      "field.age": "Age (years)",
      "field.sex": "Sex",
      "field.female": "Female",
      "field.male": "Male",
      "field.bmi": "BMI (kg/m²)",
      "field.waist": "Waist (cm)",
      "field.race": "Race / ethnicity",
      "field.education": "Education",
      "field.poverty": "Poverty ratio (0–5)",
      "field.height": "Height (cm · optional)",
      "field.weight": "Weight (kg · optional)",
      "field.weightPlaceholder": "auto from BMI",
      "race.1": "Mexican American",
      "race.2": "Other Hispanic",
      "race.3": "Non-Hispanic White",
      "race.4": "Non-Hispanic Black",
      "race.6": "Asian (Myanmar proxy)",
      "race.7": "Other / multiracial",
      "edu.1": "Less than 9th grade",
      "edu.2": "9-11th grade",
      "edu.3": "High school / GED",
      "edu.4": "Some college",
      "edu.5": "College graduate",
      "meal.title": "Weekly meals",
      "meal.hint": "Add dishes to each day. Blank nutrients are filled with training medians.",
      "meal.addDish": "Add dish",
      "meal.empty": "Search the Burmese cuisine table to build this day.",
      "meal.week": "Week overview",
      "meal.quick": "Quick start:",
      "sample.balanced": "Balanced day",
      "sample.salty": "High-salt day",
      "sample.sugary": "High-sugar day",
      "nutrient.title": "Typical daily nutrients",
      "nutrient.load": "Load sample",
      "nutrient.clear": "Clear",
      "nutrient.hint": "Leave fields blank if unknown — they are imputed, never treated as zero.",
      "model.label": "Model",
      "model.auto": "Auto (best per disease)",
      "run.label": "Run screening",
      "run.running": "Screening…",
      "result.title": "Result",
      "result.download": "Download JSON",
      "empty.title": "No screening yet",
      "empty.desc": "Add meals or nutrients on the left, then run the screening. Results include probability, the decision threshold, and the nutrients that moved the estimate most.",
      "diet.title": "Diet check",
      "diet.desc": "The score above comes mostly from age, sex, BMI and waist. What you eat is judged here against common guideline limits.",
      "diet.graded": "{ok} of {total} recorded targets on track",
      "diet.none": "No guideline nutrients were recorded for this entry.",
      "diet.aim": "Aim for {target}",
      "advice.title": "What to do next",
      "advice.none": "No specific advice for this pattern.",
      "rec.title": "Recommended foods for you",
      "rec.desc": "Chosen from the Burmese cuisine table to target the nutrients that are off for you — not a fixed list.",
      "rec.swapsTitle": "Smarter swaps",
      "rec.swapsDesc": "Better substitutes for dishes in your log.",
      "rec.add": "Add to log",
      "rec.added": "Added ✓",
      "rec.why": "Why:",
      "rec.swap": "Swap",
      "notes.title": "Notes",
      "notes.none": "All nutrients were provided; no imputation notes.",
      "risk.diabetes.title": "Diabetes",
      "risk.diabetes.sub": "Blood-sugar risk",
      "risk.htn.title": "Hypertension",
      "risk.htn.sub": "Blood-pressure risk",
      "risk.estimated": "estimated chance",
      "risk.check": "worth a check at ≥ {t}",
      "risk.high": " · high at ≥ {h}",
      "risk.checkLabel": "check {t}",
      "risk.highLabel": "high {h}",
      "risk.drivers": "What moved this score most. This shows model sensitivity, not proof of cause.",
      "risk.noDrivers": "No driver explanation available for this model.",
      "level.Low": "Low",
      "level.Elevated": "Elevated",
      "level.High": "High",
      "meta.computed": "Computed {t} · {ms} ms",
      "meta.engine": "DM: {dm} · HTN: {htn}",
      "modal.addDish": "Add a dish",
      "modal.addingTo": "Adding to {day}",
      "modal.search": "Search by English or Burmese name",
      "modal.placeholder": "e.g. Mohinga, Laphet Thoke, မုန့်ဟင်းခါး",
      "modal.start": "Start typing to search the cuisine table.",
      "modal.searching": "Searching…",
      "modal.noDishes": "No dishes found. Try another spelling.",
      "modal.add": "Add",
      "modal.added": "Added ✓",
      "footer.only": "Diet Risk Predictor · screening aid only",
      "day.title": "Day {n} · {day}",
      "day.noDishes": "No dishes yet",
      "day.summary": "{n} dish(es) · {s} servings",
      "toast.screeningDone": "Screening complete.",
      "toast.needDish": "Add at least one dish to the week before screening.",
      "toast.needNutrient": "Enter at least one nutrient value, or use “Load sample”.",
      "toast.sampleLoaded": "Sample day loaded.",
      "toast.mealSample": "{kind} day loaded for {day}.",
      "toast.dishAdded": "{dish} added to {day}.",
      "toast.offline": "API connection failed: {m}",
      "toast.cuisineMissing": "Cuisine table not loaded — meal search is unavailable, nutrient mode still works.",
      "toast.cuisineServer": "Cuisine table is not loaded on the server.",
      "auth.title": "Welcome",
      "auth.subtitle": "Sign in to save your screening history.",
      "auth.signIn": "Sign in",
      "auth.create": "Create account",
      "auth.email": "Email",
      "auth.fullName": "Full name (optional)",
      "auth.password": "Password",
      "auth.note": "Your screening history is stored on this server and only visible to your account.",
      "auth.welcome": "Signed in as {name}.",
      "auth.created": "Account created. Welcome, {name}.",
      "auth.signedOut": "Signed out.",
      "auth.required": "Please sign in first.",
      "auth.missing": "Enter your email and password.",
      "history.title": "Your history",
      "history.sub": "{n} saved screening(s)",
      "history.empty": "No screenings saved yet. Run a screening while signed in and it will appear here.",
      "history.loading": "Loading…",
      "history.view": "View",
      "history.delete": "Delete",
      "history.deleted": "History entry deleted.",
      "history.dm": "Diabetes",
      "history.htn": "Hypertension",
      "history.mode.meal": "Meal log",
      "history.mode.nutrients": "Nutrients",
      "sample.kind.balanced": "Balanced",
      "sample.kind.salty": "High-salt",
      "sample.kind.sugary": "High-sugar",
    },
    my: {
      "brand.sub": "NHANES · မြန်မာ့အစားအစာ သိရှိသည်",
      "nav.docs": "API စာတမ်း",
      "nav.signin": "ဝင်ရောက်ရန်",
      "nav.history": "ရာဇဝင်",
      "nav.signout": "ထွက်ရန်",
      "status.connecting": "ချိတ်ဆက်နေသည်…",
      "status.ready": "မော်ဒယ် {n} ခု အဆင်သင့် · {device}",
      "hero.eyebrow": "စစ်ဆေးမှု နမူနာ",
      "hero.title": "တစ်ပတ်စာ အစားအသောက်က<br />ဆီးချို၊ သွေးတိုး အန္တရာယ်ကို ဘယ်လိုပုံသွင်းလဲ နားလည်ပါ။",
      "hero.copy": "တစ်ပတ်စာ မြန်မာ့ဟင်းလျာများကို မှတ်တမ်းတင်ပါ၊ သို့မဟုတ် ပုံမှန်တစ်ရက်စာ အာဟာရဓာတ်များကို ရိုက်ထည့်ပါ။ မော်ဒယ်က သင့်ပုံစံကို ပျမ်းမျှအစားအစာနှင့် နှိုင်းယှဉ်ပြီး အဓိကအကြောင်းရင်းများကို ရှင်းပြပါမည်။",
      "hero.noteStrong": "ရောဂါရှာဖွေတွေ့ရှိမှု မဟုတ်ပါ။",
      "hero.noteText": " စစ်ဆေးမှု positive ဖြစ်လျှင် သွေးတွင်းသကြား (HbA1c) သို့မဟုတ် သွေးပေါင်ချိန် စစ်ဆေးရန် ထိုက်တန်ပါသည်။ အမြဲတမ်း ဆရာဝန်နှင့် အတည်ပြုပါ။",
      "input.title": "သင့်အချက်အလက်",
      "tab.meal": "ဟင်းလျာမှတ်တမ်း",
      "tab.nutrients": "အာဟာရဓာတ်",
      "demo.title": "အခြေခံအချက်အလက်",
      "demo.hint": "ရွေးချယ်ခွင့်ဟု မမှတ်ထားလျှင် လိုအပ်သည်",
      "field.age": "အသက် (နှစ်)",
      "field.sex": "လိင်",
      "field.female": "အမျိုးသမီး",
      "field.male": "အမျိုးသား",
      "field.bmi": "BMI (kg/m²)",
      "field.waist": "ခါးပတ်လည် (cm)",
      "field.race": "လူမျိုး / မျိုးနွယ်",
      "field.education": "ပညာရေး",
      "field.poverty": "ဆင်းရဲနွမ်းပါးမှုအချိုး (0–5)",
      "field.height": "အရပ် (cm · ရွေးချယ်ခွင့်)",
      "field.weight": "အလေးချိန် (kg · ရွေးချယ်ခွင့်)",
      "field.weightPlaceholder": "BMI မှ အလိုအလျောက်",
      "race.1": "မက္ကဆီကန် အမေရိကန်",
      "race.2": "အခြား ဟစ်စပန်းနစ်",
      "race.3": "အဖြူ",
      "race.4": "အနက်",
      "race.6": "အာရှ (မြန်မာ ကိုယ်စားပြု)",
      "race.7": "အခြား / မျိုးစုံ",
      "edu.1": "၉ တန်းအောက်",
      "edu.2": "၉-၁၁ တန်း",
      "edu.3": "အထက်တန်း / GED",
      "edu.4": "ကောလိပ် တချို့",
      "edu.5": "ကောလိပ် ဘွဲ့ရ",
      "meal.title": "တစ်ပတ်စာ ဟင်းလျာ",
      "meal.hint": "ရက်တစ်ရက်စီအတွက် ဟင်းလျာထည့်ပါ။ မဖြည့်ထားသော အာဟာရများကို သင်တန်းပျမ်းမျှဖြင့် ဖြည့်ပါမည်။",
      "meal.addDish": "ဟင်းလျာ ထည့်",
      "meal.empty": "ဤရက်အတွက် မြန်မာ့ဟင်းလျာစာရင်းမှ ရှာပါ။",
      "meal.week": "တစ်ပတ်စာ ခြုံငုံချက်",
      "meal.quick": "အမြန်စတင်ရန်:",
      "sample.balanced": "မျှတသောရက်",
      "sample.salty": "ဆားများသောရက်",
      "sample.sugary": "သကြားများသောရက်",
      "nutrient.title": "ပုံမှန်တစ်ရက်စာ အာဟာရ",
      "nutrient.load": "နမူနာ ဖွင့်",
      "nutrient.clear": "ရှင်းလင်း",
      "nutrient.hint": "မသိလျှင် ကွက်လပ်ထားပါ — ဖြည့်ပေးမည်ဖြစ်ပြီး သုညဟု မယူပါ။",
      "model.label": "မော်ဒယ်",
      "model.auto": "အလိုအလျောက် (ရောဂါအလိုက် အကောင်းဆုံး)",
      "run.label": "စစ်ဆေးမှု လုပ်",
      "run.running": "စစ်ဆေးနေသည်…",
      "result.title": "ရလဒ်",
      "result.download": "JSON ရယူ",
      "empty.title": "စစ်ဆေးမှု မရှိသေးပါ",
      "empty.desc": "ဘယ်ဘက်တွင် ဟင်းလျာ သို့မဟုတ် အာဟာရဓာတ် ထည့်ပြီး စစ်ဆေးမှု လုပ်ပါ။ ရလဒ်တွင် ဖြစ်နိုင်ခြေ၊ သတ်မှတ်အဆင့်နှင့် သင့်အမှတ်ကို အများဆုံး ရွှေ့ခဲ့သော အာဟာရများ ပါဝင်သည်။",
      "diet.title": "အစားအသောက် စစ်ဆေးချက်",
      "diet.desc": "အထက်ပါအမှတ်သည် အဓိကအားဖြင့် အသက်၊ လိင်၊ BMI နှင့် ခါးပတ်လည်မှ လာသည်။ သင်စားသောအရာကို ဤနေရာတွင် လမ်းညွှန်သတ်မှတ်ချက်များနှင့် နှိုင်းယှဉ်သည်။",
      "diet.graded": "မှတ်တမ်းတင်ထားသော ရည်မှန်းချက် {total} ခုအနက် {ok} ခု ကောင်းမွန်",
      "diet.none": "ဤထည့်သွင်းမှုအတွက် လမ်းညွှန်အာဟာရ မှတ်တမ်း မရှိပါ။",
      "diet.aim": "ရည်မှန်း {target}",
      "advice.title": "နောက်တစ်ဆင့် ဘာလုပ်မလဲ",
      "advice.none": "ဤပုံစံအတွက် သီးခြားအကြံပြုချက် မရှိပါ။",
      "rec.title": "သင့်အတွက် အကြံပြုသော အစားအစာများ",
      "rec.desc": "သင့်အတွက် မကိုက်ညီသော အာဟာရများကို ဦးတည်ရန် မြန်မာ့ဟင်းလျာစာရင်းမှ ရွေးချယ်ထားသည် — ပုံသေစာရင်း မဟုတ်ပါ။",
      "rec.swapsTitle": "ပိုကောင်းသော အစားထိုးမှုများ",
      "rec.swapsDesc": "သင့်မှတ်တမ်းထဲရှိ ဟင်းလျာများအတွက် ပိုကောင်းသော အစားထိုးများ။",
      "rec.add": "မှတ်တမ်းထဲ ထည့်",
      "rec.added": "ထည့်ပြီး ✓",
      "rec.why": "အကြောင်းရင်း:",
      "rec.swap": "အစားထိုး",
      "notes.title": "မှတ်ချက်များ",
      "notes.none": "အာဟာရအားလုံး ပေးထားသည်; ဖြည့်ရန် မှတ်ချက် မရှိပါ။",
      "risk.diabetes.title": "ဆီးချို",
      "risk.diabetes.sub": "သွေးတွင်းသကြား အန္တရာယ်",
      "risk.htn.title": "သွေးတိုး",
      "risk.htn.sub": "သွေးပေါင်ချိန် အန္တရာယ်",
      "risk.estimated": "ခန့်မှန်းခြေ ဖြစ်နိုင်ခြေ",
      "risk.check": "≥ {t} တွင် စစ်ဆေးရန် ထိုက်တန်",
      "risk.high": " · ≥ {h} တွင် မြင့်",
      "risk.checkLabel": "စစ်ဆေး {t}",
      "risk.highLabel": "မြင့် {h}",
      "risk.drivers": "ဤအမှတ်ကို အများဆုံး ရွှေ့ခဲ့သည့်အရာ။ ဤသည်မှာ မော်ဒယ်၏ တုံ့ပြန်မှုကို ပြခြင်းဖြစ်ပြီး အကြောင်းရင်း သက်သေမဟုတ်ပါ။",
      "risk.noDrivers": "ဤမော်ဒယ်အတွက် အကြောင်းရင်း ရှင်းလင်းချက် မရှိပါ။",
      "level.Low": "နည်း",
      "level.Elevated": "အလယ်အလတ်",
      "level.High": "မြင့်",
      "meta.computed": "တွက်ချက်ချိန် {t} · {ms} ms",
      "meta.engine": "ဆီးချို: {dm} · သွေးတိုး: {htn}",
      "modal.addDish": "ဟင်းလျာ ထည့်",
      "modal.addingTo": "{day} သို့ ထည့်နေသည်",
      "modal.search": "အင်္ဂလိပ် သို့မဟုတ် မြန်မာ အမည်ဖြင့် ရှာပါ",
      "modal.placeholder": "ဥပမာ Mohinga, Laphet Thoke, မုန့်ဟင်းခါး",
      "modal.start": "ဟင်းလျာစာရင်းတွင် ရှာရန် စာရိုက်ပါ။",
      "modal.searching": "ရှာနေသည်…",
      "modal.noDishes": "ဟင်းလျာ မတွေ့ပါ။ စာလုံးပေါင်း ပြောင်းကြည့်ပါ။",
      "modal.add": "ထည့်",
      "modal.added": "ထည့်ပြီး ✓",
      "footer.only": "Diet Risk Predictor · စစ်ဆေးမှု အထောက်အကူသာ",
      "day.title": "ရက် {n} · {day}",
      "day.noDishes": "ဟင်းလျာ မရှိသေးပါ",
      "day.summary": "ဟင်းလျာ {n} ခု · ဝေစု {s}",
      "toast.screeningDone": "စစ်ဆေးမှု ပြီးပါပြီ။",
      "toast.needDish": "စစ်ဆေးမီ အနည်းဆုံး ဟင်းလျာတစ်ခု ထည့်ပါ။",
      "toast.needNutrient": "အနည်းဆုံး အာဟာရတစ်ခု ထည့်ပါ၊ သို့မဟုတ် “နမူနာ ဖွင့်” ကို သုံးပါ။",
      "toast.sampleLoaded": "နမူနာရက် ဖွင့်ပြီးပါပြီ။",
      "toast.mealSample": "{day} အတွက် {kind} ရက် ဖွင့်ပြီးပါပြီ။",
      "toast.dishAdded": "{dish} ကို {day} သို့ ထည့်ပြီးပါပြီ။",
      "toast.offline": "API ချိတ်ဆက်မှု မအောင်မြင်ပါ: {m}",
      "toast.cuisineMissing": "ဟင်းလျာစာရင်း မတင်ရသေးပါ — ဟင်းလျာရှာဖွေမှု မရနိုင်ပါ၊ အာဟာရမုဒ် အလုပ်လုပ်နိုင်သည်။",
      "toast.cuisineServer": "ဆာဗာတွင် ဟင်းလျာစာရင်း မတင်ထားပါ။",
      "auth.title": "ကြိုဆိုပါသည်",
      "auth.subtitle": "စစ်ဆေးမှု ရာဇဝင် သိမ်းဆည်းရန် ဝင်ရောက်ပါ။",
      "auth.signIn": "ဝင်ရောက်ရန်",
      "auth.create": "အကောင့်ဖွင့်ရန်",
      "auth.email": "အီးမေးလ်",
      "auth.fullName": "အမည်အပြည့်အစုံ (ရွေးချယ်ခွင့်)",
      "auth.password": "စကားဝှက်",
      "auth.note": "သင့်စစ်ဆေးမှု ရာဇဝင်ကို ဤဆာဗာတွင် သိမ်းဆည်းပြီး သင့်အကောင့်တစ်ခုတည်းသာ မြင်နိုင်သည်။",
      "auth.welcome": "{name} အဖြစ် ဝင်ရောက်ပြီးပါပြီ။",
      "auth.created": "အကောင့် ဖွင့်ပြီးပါပြီ။ ကြိုဆိုပါသည် {name}။",
      "auth.signedOut": "ထွက်ပြီးပါပြီ။",
      "auth.required": "ဦးစွာ ဝင်ရောက်ပါ။",
      "auth.missing": "အီးမေးလ်နှင့် စကားဝှက် ထည့်ပါ။",
      "history.title": "သင့်ရာဇဝင်",
      "history.sub": "သိမ်းဆည်းထားသော စစ်ဆေးမှု {n} ခု",
      "history.empty": "သိမ်းဆည်းထားသော စစ်ဆေးမှု မရှိသေးပါ။ ဝင်ရောက်ထားစဉ် စစ်ဆေးမှုလုပ်လျှင် ဤနေရာတွင် ပေါ်လာပါမည်။",
      "history.loading": "တင်နေသည်…",
      "history.view": "ကြည့်",
      "history.delete": "ဖျက်",
      "history.deleted": "ရာဇဝင် ဖျက်ပြီးပါပြီ။",
      "history.dm": "ဆီးချို",
      "history.htn": "သွေးတိုး",
      "history.mode.meal": "ဟင်းလျာမှတ်တမ်း",
      "history.mode.nutrients": "အာရုံဓာတ်",
      "sample.kind.balanced": "မျှတ",
      "sample.kind.salty": "ဆားများ",
      "sample.kind.sugary": "သကြားများ",
    },
  };

  const DAY_NAMES = {
    en: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    my: ["တနင်္လာ", "အင်္ဂါ", "ဗုဒ္ဓဟူး", "ကြာသပတေး", "သောကြာ", "စနေ", "တနင်္ဂနွေ"],
  };
  const DAY_SHORT = {
    en: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    my: ["တနင်္လာ", "အင်္ဂါ", "ဗုဒ္ဓဟူး", "ကြာသပတေး", "သောကြာ", "စနေ", "တနင်္ဂနွေ"],
  };

  const NUTRIENT_MY = {
    calories: "ကယ်လိုရီ", protein_g: "ပရိုတင်း", carbs_g: "ကာဗိုဟိုက်ဒရိတ်",
    sugar_g: "သကြား", fiber_g: "ဖိုက်ဘာ", total_fat_g: "စုစုပေါင်းအဆီ",
    sat_fat_g: "ပြည့်ဝဆီ", cholesterol_mg: "ကိုလက်စထရော", sodium_mg: "ဆိုဒီယမ်",
    potassium_mg: "ပိုတက်စီယမ်", calcium_mg: "ကယ်လ်ဆီယမ်", magnesium_mg: "မဂ္ဂနီဆီယမ်",
    iron_mg: "သံ", zinc_mg: "သွပ်", vit_c_mg: "ဗီတာမင် C", vit_b6_mg: "ဗီတာမင် B6",
    vit_b12_mcg: "ဗီတာမင် B12", vit_d_mcg: "ဗီတာမင် D", caffeine_mg: "ကဖိန်း",
    alcohol_g: "အရက်",
  };

  const FEATURE_MY = {
    age: "အသက်", gender: "လိင်", race_ethnicity: "လူမျိုး", education: "ပညာရေး",
    poverty_ratio: "ဆင်းရဲနွမ်းပါးမှုအချိုး", bmi: "BMI", waist_cm: "ခါးပတ်လည်",
    weight_kg: "အလေးချိန်", height_cm: "အရပ်", calories_avg: "ကယ်လိုရီ",
    protein_g_avg: "ပရိုတင်း", carbs_g_avg: "ကာဗိုဟိုက်ဒရိတ်", sugar_g_avg: "သကြား",
    fiber_g_avg: "ဖိုက်ဘာ", total_fat_g_avg: "စုစုပေါင်းအဆီ", sat_fat_g_avg: "ပြည့်ဝဆီ",
    cholesterol_mg_avg: "ကိုလက်စထရော", sodium_mg_avg: "ဆိုဒီယမ်",
    potassium_mg_avg: "ပိုတက်စီယမ်", calcium_mg_avg: "ကယ်လ်ဆီယမ်",
    magnesium_mg_avg: "မဂ္ဂနီဆီယမ်", iron_mg_avg: "သံ", zinc_mg_avg: "သွပ်",
    vit_c_mg_avg: "ဗီတာမင် C", vit_b6_mg_avg: "ဗီတာမင် B6",
    vit_b12_mcg_avg: "ဗီတာမင် B12", vit_d_mcg_avg: "ဗီတာမင် D",
    caffeine_mg_avg: "ကဖိန်း", alcohol_g_avg: "အရက်",
    carb_pct_cal: "ကယ်လိုရီတွင် ကာဗိုဟိုက်ဒရိတ်အချိုး",
    fat_pct_cal: "ကယ်လိုရီတွင် အဆီအချိုး",
    protein_pct_cal: "ကယ်လိုရီတွင် ပရိုတင်းအချိုး",
    na_k_ratio: "ဆိုဒီယမ် / ပိုတက်စီယမ် အချိုး",
    diet_missing: "အစားအသောက် မှတ်တမ်း မပြည့်စုံ",
  };

  const MODEL_LABELS = {
    auto: "Auto",
    xgb_static_diet: "XGBoost · diet",
    xgb_extended: "XGBoost · extended",
    lr_static_diet: "Logistic regression",
    mlp_static_diet: "Neural net (MLP)",
    transformer_v2: "Transformer v2",
    xgboost: "XGBoost",
    transformer_original: "Transformer · original",
    transformer_balanced: "Transformer · balanced",
  };

  const SAMPLES = {
    balanced: ["Mohinga", "Laphet Thoke", "Brown Rice Htamin", "Butter Bean Curry", "Pennywort Salad"],
    salty: ["Mohinga", "Dried Fish Salad", "Pork Curry", "Fish Curry", "Fried Rice with Egg"],
    sugary: ["Mango Sticky Rice", "Coconut Rice", "Bubble Tea", "Myanmar Milk Tea", "Fresh Orange Juice"],
  };

  const SAMPLE_NUTRIENTS = {
    calories: 2200, protein_g: 82, carbs_g: 295, sugar_g: 58, fiber_g: 10,
    total_fat_g: 78, sat_fat_g: 24, cholesterol_mg: 280, sodium_mg: 3600,
    potassium_mg: 1900, calcium_mg: 780, magnesium_mg: 255, iron_mg: 12,
    zinc_mg: 9, vit_c_mg: 65, vit_b6_mg: 1.5, vit_b12_mcg: 4.2,
    vit_d_mcg: 3.8, caffeine_mg: 160, alcohol_g: 5,
  };

  const FEATURE_LABELS = {
    age: "Age", gender: "Sex", race_ethnicity: "Race / ethnicity",
    education: "Education", poverty_ratio: "Poverty ratio",
    bmi: "BMI", waist_cm: "Waist circumference", weight_kg: "Weight", height_cm: "Height",
    carbs_g_avg: "Carbohydrate", sugar_g_avg: "Sugar", fiber_g_avg: "Fibre",
    total_fat_g_avg: "Total fat", sat_fat_g_avg: "Saturated fat",
    cholesterol_mg_avg: "Cholesterol", sodium_mg_avg: "Sodium",
    potassium_mg_avg: "Potassium", calcium_mg_avg: "Calcium",
    magnesium_mg_avg: "Magnesium", iron_mg_avg: "Iron", zinc_mg_avg: "Zinc",
    vit_c_mg_avg: "Vitamin C", vit_b6_mg_avg: "Vitamin B6",
    vit_b12_mcg_avg: "Vitamin B12", vit_d_mcg_avg: "Vitamin D",
    caffeine_mg_avg: "Caffeine", alcohol_g_avg: "Alcohol",
    calories_avg: "Calories", protein_g_avg: "Protein",
    carb_pct_cal: "Carb share of calories", fat_pct_cal: "Fat share of calories",
    protein_pct_cal: "Protein share of calories", na_k_ratio: "Sodium / potassium ratio",
  };

  const state = {
    meta: null,
    health: null,
    mode: "meal",
    activeDay: 0,
    targetDay: null,
    days: Array.from({ length: 7 }, () => []),
    nutrientLabels: {},
    lastResponse: null,
    lastRequest: null,
    searchTimer: null,
    searchSeq: 0,
    lang: (localStorage.getItem(LANG_KEY) || "en").startsWith("my") ? "my" : "en",
    token: localStorage.getItem(TOKEN_KEY) || null,
    user: null,
    authMode: "login",
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const num = (v) => (v === "" || v === null || v === undefined ? null : Number(v));

  const t = (key, vars) => {
    const dict = I18N[state.lang] || I18N.en;
    let text = dict[key] ?? I18N.en[key] ?? key;
    if (vars) {
      Object.entries(vars).forEach(([k, v]) => {
        text = text.replace(new RegExp(`\\{${k}\\}`, "g"), v);
      });
    }
    return text;
  };

  const dayNames = () => DAY_NAMES[state.lang] || DAY_NAMES.en;
  const dayShort = () => DAY_SHORT[state.lang] || DAY_SHORT.en;
  const nutrientLabel = (n) => (state.lang === "my" && NUTRIENT_MY[n.key]) || n.label;
  const modelLabel = (m) => (m === "auto" ? t("model.auto") : (MODEL_LABELS[m] || human(m)));

  const human = (s) => MODEL_LABELS[s] || String(s || "")
    .replace(/_/g, " ")
    .replace(/\bmcg\b/gi, "µg")
    .replace(/\b\w/g, (c) => c.toUpperCase());

  const featureLabel = (key) => {
    const k = String(key);
    if (k.includes("=")) {
      const [base, val] = k.split("=");
      if (base === "gender") return `${t("field.sex")}: ${val === "1" ? t("field.male") : t("field.female")}`;
      if (base === "race_ethnicity") return `${t("field.race")} ${val}`;
    }
    if (state.lang === "my" && FEATURE_MY[k]) return FEATURE_MY[k];
    return FEATURE_LABELS[k] || state.nutrientLabels[k.replace(/_avg$/, "")] || human(k);
  };

  const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));

  const fmtPct = (v) => `${(Number(v) * 100).toFixed(1)}%`;
  const fmtNum = (v, d = 2) => (v === null || v === undefined ? "—" : Number(v).toFixed(d));
  const fmtDateTime = (iso) => {
    if (!iso) return "";
    try { return new Date(iso).toLocaleString(state.lang === "my" ? "my-MM" : undefined); }
    catch { return iso; }
  };

  function toast(message, kind = "") {
    const el = $("#toast");
    el.textContent = message;
    el.className = `toast show ${kind}`.trim();
    clearTimeout(el._timer);
    el._timer = setTimeout(() => { el.className = "toast hidden"; }, 3400);
  }

  function authHeaders() {
    return state.token ? { Authorization: `Bearer ${state.token}` } : {};
  }

  async function fetchJSON(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...authHeaders(), ...(options.headers || {}) },
      ...options,
    });
    let data = null;
    try { data = await res.json(); } catch { /* non-JSON */ }
    if (!res.ok) {
      const detail = data && (data.detail || data.message);
      const err = new Error(detail ? (typeof detail === "string" ? detail : JSON.stringify(detail))
        : `Request failed (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  /* ── Language ─────────────────────────────────────────────────────────── */
  function applyI18n() {
    document.documentElement.lang = state.lang;
    $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
    $$("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
    $$("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t(el.dataset.i18nPlaceholder); });
    $$(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === state.lang));
    const weight = $("#d_weight");
    if (weight) weight.placeholder = t("field.weightPlaceholder");

    if (state.meta) {
      renderNutrientInputs(state.meta.nutrients);
      renderModelOptions(state.meta.available_models);
    }
    renderDayTabs();
    renderDay();
    renderWeek();
    if (state.health) renderStatus(state.health);
    else setStatus(t("status.connecting"), "muted");
    if (state.lastResponse) renderResults(state.lastResponse, { silent: true });
  }

  async function setLanguage(lang, { sync = true } = {}) {
    const next = lang === "my" ? "my" : "en";
    if (next === state.lang) return;
    state.lang = next;
    localStorage.setItem(LANG_KEY, next);
    applyI18n();
    if (sync && state.user) {
      try { await fetchJSON("/auth/language", { method: "PUT", body: JSON.stringify({ language: next }) }); }
      catch { /* ignore sync failure */ }
    }
    if (state.lastRequest) {
      const payload = { ...state.lastRequest.payload, lang: next };
      submitScreening(state.lastRequest.endpoint, payload, { silent: true }).catch(() => {});
    }
  }

  /* ── Boot ─────────────────────────────────────────────────────────────── */
  async function init() {
    bindStaticEvents();
    renderDayTabs();
    renderDay();
    renderWeek();
    applyI18n();
    updateAccountUI();
    await Promise.all([loadServerInfo(), maybeLoadUser()]);
  }

  async function loadServerInfo() {
    try {
      const [meta, health] = await Promise.all([fetchJSON("/meta"), fetchJSON("/health")]);
      state.meta = meta;
      state.health = health;
      state.nutrientLabels = Object.fromEntries(meta.nutrients.map((n) => [n.key, n.label]));
      applyI18n();
      if (!meta.cuisine_available) toast(t("toast.cuisineMissing"), "error");
    } catch (err) {
      setStatus(t("status.connecting"), "warn");
      $("#footStatus").textContent = t("toast.offline", { m: err.message });
      toast(t("toast.offline", { m: err.message }), "error");
    }
  }

  function setStatus(text, kind = "ok") {
    const pill = $("#statusPill");
    pill.className = `pill pill-${kind}`;
    pill.innerHTML = `<span class="dot"></span> ${escapeHtml(text)}`;
  }

  function renderStatus(health) {
    const models = health.available_models || {};
    const count = new Set([...(models.diabetes || []), ...(models.hypertension || [])]).size;
    setStatus(t("status.ready", { n: count, device: health.device || "cpu" }), "ok");
    const cuisine = health.cuisine_dishes ? `${health.cuisine_dishes} dishes` : "cuisine missing";
    $("#footStatus").textContent = `${health.device || "cpu"} · ${cuisine} · v5.0`;
  }

  function renderModelOptions(available) {
    const models = new Set(["auto"]);
    Object.values(available || {}).forEach((list) => (list || []).forEach((m) => models.add(m)));
    const select = $("#modelSelect");
    const current = select.value;
    select.innerHTML = "";
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = modelLabel(m);
      select.appendChild(opt);
    });
    if (models.has(current)) select.value = current;
  }

  /* ── Static events ────────────────────────────────────────────────────── */
  function bindStaticEvents() {
    $("#tabMeal").addEventListener("click", () => setMode("meal"));
    $("#tabNutrients").addEventListener("click", () => setMode("nutrients"));
    $("#addDishBtn").addEventListener("click", () => openDishModal(state.activeDay));
    $$("[data-close]").forEach((el) => el.addEventListener("click", closeDishModal));
    $$("[data-close-auth]").forEach((el) => el.addEventListener("click", closeAuth));
    $$("[data-close-history]").forEach((el) => el.addEventListener("click", closeHistory));
    $$(".lang-btn").forEach((b) => b.addEventListener("click", () => setLanguage(b.dataset.lang)));
    $("#predictBtn").addEventListener("click", runScreening);
    $("#downloadBtn").addEventListener("click", downloadJSON);
    $("#loadSampleBtn").addEventListener("click", loadNutrientSample);
    $("#clearNutrientsBtn").addEventListener("click", clearNutrients);
    $("#dishSearch").addEventListener("input", debounce(onDishSearch, 220));
    $$(".chip-btn[data-sample]").forEach((btn) => {
      btn.addEventListener("click", () => loadMealSample(btn.dataset.sample));
    });
    $("#signInBtn").addEventListener("click", openAuth);
    $("#historyBtn").addEventListener("click", openHistory);
    $("#signOutBtn").addEventListener("click", signOut);
    $("#authTabLogin").addEventListener("click", () => setAuthMode("login"));
    $("#authTabRegister").addEventListener("click", () => setAuthMode("register"));
    $("#authForm").addEventListener("submit", onAuthSubmit);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { closeDishModal(); closeAuth(); closeHistory(); }
    });
  }

  function debounce(fn, ms) {
    return (...args) => {
      clearTimeout(state.searchTimer);
      state.searchTimer = setTimeout(() => fn(...args), ms);
    };
  }

  function setMode(mode) {
    state.mode = mode;
    const meal = mode === "meal";
    $("#tabMeal").classList.toggle("active", meal);
    $("#tabNutrients").classList.toggle("active", !meal);
    $("#tabMeal").setAttribute("aria-selected", String(meal));
    $("#tabNutrients").setAttribute("aria-selected", String(!meal));
    $("#mealMode").classList.toggle("hidden", !meal);
    $("#nutrientMode").classList.toggle("hidden", meal);
  }

  /* ── Meal log ─────────────────────────────────────────────────────────── */
  function renderDayTabs() {
    const wrap = $("#dayTabs");
    wrap.innerHTML = "";
    dayNames().forEach((day, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "day-tab";
      btn.dataset.day = String(i);
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(i === state.activeDay));
      btn.addEventListener("click", () => {
        state.activeDay = i;
        updateDayTabContent();
        renderDay();
      });
      wrap.appendChild(btn);
    });
    updateDayTabContent();
  }

  function updateDayTabContent() {
    const names = dayNames();
    const short = dayShort();
    names.forEach((day, i) => {
      const btn = $(`.day-tab[data-day="${i}"]`);
      if (!btn) return;
      const count = state.days[i].length;
      btn.classList.toggle("active", i === state.activeDay);
      btn.setAttribute("aria-selected", String(i === state.activeDay));
      btn.innerHTML = state.lang === "my"
        ? `<b>${escapeHtml(short[i])}</b><span class="count">${count || "–"}</span>`
        : `<b>${escapeHtml(short[i])}</b><span>${escapeHtml(day.slice(0, 3))}</span><span class="count">${count || "–"}</span>`;
    });
  }

  function renderDay() {
    updateDayTabContent();
    const day = state.activeDay;
    $("#dayTitle").textContent = t("day.title", { n: day + 1, day: dayNames()[day] });
    const items = state.days[day];
    const summary = $("#daySummary");
    if (!items.length) {
      summary.textContent = t("day.noDishes");
    } else {
      const servings = items.reduce((s, d) => s + Number(d.servings || 1), 0);
      summary.textContent = t("day.summary", { n: items.length, s: servings.toFixed(1) });
    }

    const wrap = $("#dayItems");
    wrap.innerHTML = "";
    if (!items.length) {
      wrap.classList.add("empty-chips");
      wrap.innerHTML = `<p class="muted small">${escapeHtml(t("meal.empty"))}</p>`;
      return;
    }
    wrap.classList.remove("empty-chips");
    items.forEach((item, idx) => {
      const chip = document.createElement("span");
      chip.className = "dish-chip";
      chip.innerHTML = `
        <span class="name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</span>
        <span class="stepper">
          <button type="button" data-step="-1" aria-label="Fewer servings">−</button>
          <span class="val">${Number(item.servings).toFixed(1)}</span>
          <button type="button" data-step="1" aria-label="More servings">＋</button>
        </span>
        <button class="chip-x" type="button" aria-label="Remove ${escapeHtml(item.name)}">✕</button>`;
      chip.querySelectorAll("[data-step]").forEach((b) => {
        b.addEventListener("click", () => {
          item.servings = Math.max(0.5, Math.round((Number(item.servings) + Number(b.dataset.step) * 0.5) * 10) / 10);
          renderDay();
        });
      });
      chip.querySelector(".chip-x").addEventListener("click", () => {
        state.days[day].splice(idx, 1);
        renderDay();
        renderWeek();
      });
      wrap.appendChild(chip);
    });
    renderWeek();
  }

  function renderWeek() {
    const wrap = $("#weekOverview");
    wrap.innerHTML = "";
    const short = dayShort();
    state.days.forEach((items, i) => {
      const cell = document.createElement("div");
      cell.className = `week-cell${items.length ? " has-items" : ""}`;
      const label = items.length ? `${items.length}` : "–";
      cell.innerHTML = `<b>${escapeHtml(short[i])}</b>${label}`;
      wrap.appendChild(cell);
    });
  }

  function loadMealSample(kind) {
    const dishes = SAMPLES[kind] || [];
    state.days[state.activeDay] = dishes.map((name) => ({ name, servings: 1 }));
    renderDay();
    renderWeek();
    toast(t("toast.mealSample", {
      kind: t(`sample.kind.${kind}`), day: dayNames()[state.activeDay],
    }));
  }

  /* ── Dish search modal ────────────────────────────────────────────────── */
  function openDishModal(day) {
    if (state.meta && state.meta.cuisine_available === false) {
      toast(t("toast.cuisineServer"), "error");
      return;
    }
    state.targetDay = day;
    $("#modalDayLabel").textContent = t("modal.addingTo", { day: dayNames()[day] });
    $("#dishSearch").value = "";
    $("#dishModal").classList.remove("hidden");
    document.body.style.overflow = "hidden";
    setTimeout(() => $("#dishSearch").focus(), 30);
    onDishSearch();
  }

  function closeDishModal() {
    $("#dishModal").classList.add("hidden");
    document.body.style.overflow = "";
  }

  async function onDishSearch() {
    const q = $("#dishSearch").value.trim();
    const box = $("#dishResults");
    const seq = ++state.searchSeq;
    box.innerHTML = `<p class="muted small">${escapeHtml(t("modal.searching"))}</p>`;
    try {
      const rows = await fetchJSON("/cuisine/search", {
        method: "POST",
        body: JSON.stringify({ query: q || null, limit: 24 }),
      });
      if (seq !== state.searchSeq) return;
      renderDishResults(rows);
    } catch (err) {
      if (seq !== state.searchSeq) return;
      box.innerHTML = `<p class="muted small">${escapeHtml(err.message)}</p>`;
    }
  }

  function renderDishResults(rows) {
    const box = $("#dishResults");
    if (!rows || !rows.length) {
      box.innerHTML = `<p class="muted small">${escapeHtml(t("modal.noDishes"))}</p>`;
      return;
    }
    box.innerHTML = "";
    rows.forEach((row) => {
      const el = document.createElement("div");
      el.className = "dish-row";
      const macros = [
        row.calories_kcal != null ? `${Math.round(row.calories_kcal)} kcal` : null,
        row.sodium_mg != null ? `${Math.round(row.sodium_mg)} mg sodium` : null,
        row.sugar_g != null ? `${Number(row.sugar_g).toFixed(1)} g sugar` : null,
        row.fiber_g != null ? `${Number(row.fiber_g).toFixed(1)} g fibre` : null,
      ].filter(Boolean).join(" · ");
      el.innerHTML = `
        <div class="dish-info">
          <b>${escapeHtml(row.dish_name || "Unnamed dish")}</b>
          <span>${escapeHtml(row.dish_name_burmese || "")}${row.category ? " · " + escapeHtml(row.category) : ""}</span>
          <div class="dish-macros">${escapeHtml(macros)}</div>
        </div>
        <button class="btn btn-soft" type="button">${escapeHtml(t("modal.add"))}</button>`;
      el.querySelector("button").addEventListener("click", (e) => {
        state.days[state.targetDay].push({ name: row.dish_name, servings: 1 });
        e.currentTarget.textContent = t("modal.added");
        e.currentTarget.disabled = true;
        renderDay();
        renderWeek();
        toast(t("toast.dishAdded", { dish: row.dish_name, day: dayNames()[state.targetDay] }));
      });
      box.appendChild(el);
    });
  }

  /* ── Nutrient form ────────────────────────────────────────────────────── */
  function renderNutrientInputs(nutrients) {
    const grid = $("#nutrientGrid");
    const values = {};
    $$("#nutrientGrid input").forEach((el) => { values[el.id] = el.value; });
    grid.innerHTML = "";
    nutrients.forEach((n) => {
      const label = document.createElement("label");
      label.className = "field";
      label.innerHTML = `<span>${escapeHtml(nutrientLabel(n))} <em>${escapeHtml(n.unit)}</em></span>
        <input id="n_${n.key}" type="number" step="any" min="0" placeholder="—" />`;
      grid.appendChild(label);
      if (values[`n_${n.key}`]) grid.querySelector(`#n_${n.key}`).value = values[`n_${n.key}`];
    });
  }

  function loadNutrientSample() {
    Object.entries(SAMPLE_NUTRIENTS).forEach(([key, value]) => {
      const el = $(`#n_${key}`);
      if (el) el.value = value;
    });
    toast(t("toast.sampleLoaded"));
  }

  function clearNutrients() {
    $$("#nutrientGrid input").forEach((el) => { el.value = ""; });
  }

  /* ── Screening ────────────────────────────────────────────────────────── */
  function readDemographics() {
    const demo = {
      age: num($("#d_age").value),
      gender: num($("#d_gender").value),
      bmi: num($("#d_bmi").value),
      waist_cm: num($("#d_waist").value),
      race_ethnicity: num($("#d_race").value),
      height_cm: num($("#d_height").value),
      weight_kg: num($("#d_weight").value),
    };
    if (demo.height_cm && !demo.weight_kg && demo.bmi) {
      demo.weight_kg = demo.bmi * (demo.height_cm / 100) ** 2;
    }
    const required = [
      ["age", "Age"], ["gender", "Sex"], ["bmi", "BMI"], ["waist_cm", "Waist"],
    ];
    for (const [key, label] of required) {
      if (demo[key] === null || Number.isNaN(demo[key])) {
        throw new Error(`${label} is required.`);
      }
    }
    return demo;
  }

  function setLoading(loading) {
    const btn = $("#predictBtn");
    btn.disabled = loading;
    $(".spinner", btn).classList.toggle("hidden", !loading);
    $(".btn-label", btn).textContent = loading ? t("run.running") : t("run.label");
  }

  function showFormError(message) {
    const el = $("#formError");
    el.textContent = message || "";
    el.classList.toggle("hidden", !message);
  }

  async function runScreening() {
    showFormError("");
    const model = $("#modelSelect").value || "auto";
    let demo;
    try {
      demo = readDemographics();
    } catch (err) {
      showFormError(err.message);
      toast(err.message, "error");
      return;
    }

    let endpoint, payload;
    if (state.mode === "meal") {
      const totalDishes = state.days.reduce((s, d) => s + d.length, 0);
      if (!totalDishes) {
        showFormError(t("toast.needDish"));
        toast(t("toast.needDish"), "error");
        return;
      }
      endpoint = "/predict/meal-log";
      payload = {
        weekly_log: state.days.map((day) => ({ dishes: day })),
        demographics: demo,
        model,
      };
    } else {
      const daily = {};
      let given = 0;
      if (state.meta) {
        state.meta.nutrients.forEach((n) => {
          const v = num($(`#n_${n.key}`)?.value);
          if (v !== null && !Number.isNaN(v)) { daily[n.key] = v; given += 1; }
        });
      }
      if (!given) {
        showFormError(t("toast.needNutrient"));
        toast(t("toast.needNutrient"), "error");
        return;
      }
      endpoint = "/predict/single-day";
      payload = { daily_nutrients: daily, demographics: demo, model };
    }

    setLoading(true);
    try {
      await submitScreening(endpoint, payload);
      toast(t("toast.screeningDone"));
    } catch (err) {
      showFormError(err.message);
      toast(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  async function submitScreening(endpoint, payload, { silent = false } = {}) {
    const body = { ...payload, lang: state.lang };
    const data = await fetchJSON(endpoint, { method: "POST", body: JSON.stringify(body) });
    state.lastResponse = data;
    state.lastRequest = { endpoint, payload };
    renderResults(data);
    if (!silent) showFormError("");
    return data;
  }

  /* ── Results ──────────────────────────────────────────────────────────── */
  function renderResults(data) {
    $("#emptyState").classList.add("hidden");
    $("#resultWrap").classList.remove("hidden");
    $("#downloadBtn").classList.remove("hidden");

    const cards = $("#resultCards");
    cards.innerHTML = "";
    [
      ["diabetes", t("risk.diabetes.title"), t("risk.diabetes.sub")],
      ["hypertension", t("risk.htn.title"), t("risk.htn.sub")],
    ].forEach(([key, title, subtitle]) => {
      cards.appendChild(riskCard(title, subtitle, data[key]));
    });

    renderDietCheck(data.diet_check);

    const advice = $("#adviceList");
    advice.innerHTML = "";
    (data.advice || []).forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      advice.appendChild(li);
    });
    if (!(data.advice || []).length) {
      advice.innerHTML = `<li>${escapeHtml(t("advice.none"))}</li>`;
    }

    renderRecommendations(data.recommendations || [], data.swaps || []);

    const notes = $("#notesList");
    notes.innerHTML = "";
    (data.notes || []).forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      notes.appendChild(li);
    });
    if (!(data.notes || []).length) {
      notes.innerHTML = `<li>${escapeHtml(t("notes.none"))}</li>`;
    }

    $("#metaTime").textContent = t("meta.computed", {
      t: fmtDateTime(data.timestamp), ms: fmtNum(data.inference_ms, 1),
    });
    $("#metaEngine").textContent = t("meta.engine", {
      dm: human(data.diabetes?.engine), htn: human(data.hypertension?.engine),
    });
    $("#resultWrap").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderDietCheck(items) {
    const wrap = $("#dietCheck");
    wrap.innerHTML = "";
    const list = items || [];
    const graded = list.filter((i) => i.status !== "unknown");
    const ok = graded.filter((i) => i.status === "good").length;
    $("#dietSummary").textContent = graded.length
      ? t("diet.graded", { ok, total: graded.length })
      : t("diet.none");
    list.forEach((i) => {
      const row = document.createElement("div");
      row.className = `diet-row ${escapeHtml(i.status)}`;
      row.innerHTML = `<span class="diet-status">${escapeHtml(i.status_label)}</span>
        <span class="diet-name"><b>${escapeHtml(i.label)}</b><small>${escapeHtml(t("diet.aim", { target: i.target }))}</small></span>
        <span class="diet-val">${i.value === null || i.value === undefined ? "—" : Number(i.value).toLocaleString(undefined, { maximumFractionDigits: String(i.unit).startsWith("mg") ? 0 : 1 })} <small>${escapeHtml(i.unit)}</small></span>`;
      wrap.appendChild(row);
    });
  }

  function riskCard(title, subtitle, r) {
    const level = String(r?.risk_level || "Low");
    const levelKey = level.toLowerCase();
    const levelLabel = r?.risk_level_label || t(`level.${level}`);
    const prob = Number(r?.probability || 0);
    const thr = Number(r?.threshold || 0.5);
    const pct = Math.min(100, Math.max(0, prob * 100));
    const thrPct = Math.min(100, Math.max(0, thr * 100));
    const hi = r?.high_threshold != null ? Number(r.high_threshold) : null;
    const hiPct = hi != null ? Math.min(100, Math.max(0, hi * 100)) : 0;

    const card = document.createElement("article");
    card.className = `risk-card risk-${levelKey}`;
    const drivers = (r?.top_drivers || []).map((d) => {
      const up = Number(d.contribution) >= 0;
      const label = featureLabel(d.feature);
      const tag = up
        ? (state.lang === "my" ? "▲ တိုးစေ" : "▲ raises")
        : (state.lang === "my" ? "▼ လျှော့" : "▼ lowers");
      return `<div class="driver-row">
        <span class="feature">${escapeHtml(label)}</span>
        <span class="driver-tag ${up ? "up" : "down"}">${tag}</span>
        <span>${up ? "+" : ""}${fmtNum(d.contribution, 3)}</span>
      </div>`;
    }).join("");

    card.innerHTML = `
      <div class="risk-head">
        <div class="risk-title">
          <div>
            <h3>${escapeHtml(title)}</h3>
            <span class="muted small">${escapeHtml(subtitle)}</span>
          </div>
          <span class="risk-badge ${levelKey}">${escapeHtml(levelLabel)}</span>
        </div>
        <div class="risk-prob">
          <b>${fmtPct(prob)}</b>
          <span>${escapeHtml(t("risk.estimated"))}</span>
        </div>
      </div>
      <div class="meter" role="img" aria-label="${escapeHtml(title)} ${fmtPct(prob)}, ${fmtPct(thr)}">
        <div class="meter-fill" style="width:${pct}%"></div>
        <div class="meter-thr" style="left:${thrPct}%" data-label="${escapeHtml(t("risk.checkLabel", { t: fmtPct(thr) }))}"></div>
        ${hi != null ? `<div class="meter-thr meter-high" style="left:${hiPct}%" data-label="${escapeHtml(t("risk.highLabel", { h: fmtPct(hi) }))}"></div>` : ""}
      </div>
      <div class="meter-legend">
        <span>0%</span>
        <span>${escapeHtml(t("risk.check", { t: fmtPct(thr) }))}${hi != null ? escapeHtml(t("risk.high", { h: fmtPct(hi) })) : ""}</span>
        <span>100%</span>
      </div>
      <div class="drivers">
        ${drivers ? `<div class="drivers-title">${escapeHtml(t("risk.drivers"))}</div>` : ""}
        ${drivers || `<div class="muted small">${escapeHtml(t("risk.noDrivers"))}</div>`}
      </div>
      <div class="muted small" style="margin-top:12px">${escapeHtml(r?.method || "")}</div>`;
    return card;
  }

  function renderRecommendations(recs, swaps) {
    const list = $("#recList");
    list.innerHTML = "";
    if (!recs.length) {
      list.innerHTML = `<p class="muted small">—</p>`;
    }
    recs.forEach((rec) => {
      const row = document.createElement("div");
      row.className = "rec-row";
      const reasons = (rec.reasons || []).map((r) => `<span class="rec-reason">${escapeHtml(r)}</span>`).join("");
      row.innerHTML = `
        <div class="rec-info">
          <b>${escapeHtml(rec.dish_name)}</b>
          <span class="muted small">${escapeHtml(rec.dish_name_burmese || "")}${rec.category ? " · " + escapeHtml(rec.category) : ""}</span>
          <div class="rec-meta">${rec.calories_kcal != null ? `${Math.round(rec.calories_kcal)} kcal` : ""}
            ${rec.sodium_mg != null ? ` · ${Math.round(rec.sodium_mg)} mg sodium` : ""}
            ${rec.fiber_g != null ? ` · ${Number(rec.fiber_g).toFixed(1)} g fibre` : ""}</div>
          ${reasons ? `<div class="rec-reasons">${escapeHtml(t("rec.why"))} ${reasons}</div>` : ""}
        </div>
        <button class="btn btn-soft" type="button">${escapeHtml(t("rec.add"))}</button>`;
      row.querySelector("button").addEventListener("click", (e) => {
        state.days[state.activeDay].push({ name: rec.dish_name, servings: 1 });
        e.currentTarget.textContent = t("rec.added");
        e.currentTarget.disabled = true;
        renderDay();
        renderWeek();
        toast(t("toast.dishAdded", { dish: rec.dish_name, day: dayNames()[state.activeDay] }));
      });
      list.appendChild(row);
    });

    const swapWrap = $("#swapWrap");
    const swapList = $("#swapList");
    swapList.innerHTML = "";
    if (!swaps || !swaps.length) {
      swapWrap.classList.add("hidden");
      return;
    }
    swapWrap.classList.remove("hidden");
    swaps.forEach((swap) => {
      const row = document.createElement("div");
      row.className = "swap-row";
      row.innerHTML = `
        <div class="swap-info">
          <span class="swap-from">${escapeHtml(swap.from?.dish_name || "")}</span>
          <span class="swap-arrow">→</span>
          <span class="swap-to">${escapeHtml(swap.to?.dish_name || "")}</span>
          ${swap.reason ? `<div class="muted small">${escapeHtml(swap.reason)}</div>` : ""}
        </div>`;
      swapList.appendChild(row);
    });
  }

  function downloadJSON() {
    if (!state.lastResponse) return;
    const blob = new Blob([JSON.stringify(state.lastResponse, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `diet-risk-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  /* ── Auth ─────────────────────────────────────────────────────────────── */
  async function maybeLoadUser() {
    if (!state.token) return;
    try {
      const data = await fetchJSON("/auth/me");
      state.user = data.user;
      if (data.user.language && !localStorage.getItem(LANG_KEY)) {
        state.lang = data.user.language.startsWith("my") ? "my" : "en";
        applyI18n();
      }
    } catch (err) {
      if (err.status === 401) {
        state.token = null;
        localStorage.removeItem(TOKEN_KEY);
      }
    } finally {
      updateAccountUI();
    }
  }

  function updateAccountUI() {
    const signIn = $("#signInBtn");
    const box = $("#userBox");
    if (state.user) {
      signIn.classList.add("hidden");
      box.classList.remove("hidden");
      $("#userName").textContent = state.user.full_name || state.user.email;
    } else {
      signIn.classList.remove("hidden");
      box.classList.add("hidden");
      $("#userName").textContent = "";
    }
  }

  function openAuth() {
    if (state.user) return;
    setAuthMode("login");
    $("#authError").classList.add("hidden");
    $("#authForm").reset();
    $("#authModal").classList.remove("hidden");
    document.body.style.overflow = "hidden";
    setTimeout(() => $("#authEmail").focus(), 30);
  }

  function closeAuth() {
    $("#authModal").classList.add("hidden");
    document.body.style.overflow = "";
  }

  function setAuthMode(mode) {
    state.authMode = mode;
    const register = mode === "register";
    $("#authTabLogin").classList.toggle("active", !register);
    $("#authTabRegister").classList.toggle("active", register);
    $("#authNameField").classList.toggle("hidden", !register);
    $("#authPassword").autocomplete = register ? "new-password" : "current-password";
    $(".btn-label", $("#authSubmit")).textContent = register ? t("auth.create") : t("auth.signIn");
    $("#authError").classList.add("hidden");
  }

  async function onAuthSubmit(e) {
    e.preventDefault();
    const email = $("#authEmail").value.trim();
    const password = $("#authPassword").value;
    const fullName = $("#authName").value.trim();
    if (!email || !password) {
      showAuthError(t("auth.missing"));
      return;
    }
    const btn = $("#authSubmit");
    btn.disabled = true;
    $(".spinner", btn).classList.remove("hidden");
    try {
      const endpoint = state.authMode === "register" ? "/auth/register" : "/auth/login";
      const body = state.authMode === "register"
        ? { email, password, full_name: fullName, language: state.lang }
        : { email, password };
      const data = await fetchJSON(endpoint, { method: "POST", body: JSON.stringify(body) });
      state.token = data.token;
      state.user = data.user;
      localStorage.setItem(TOKEN_KEY, data.token);
      if (data.user.language === "my" || data.user.language === "en") {
        if (state.authMode === "login" && data.user.language !== state.lang) {
          state.lang = data.user.language;
          localStorage.setItem(LANG_KEY, state.lang);
          applyI18n();
        }
      }
      updateAccountUI();
      closeAuth();
      const name = data.user.full_name || data.user.email;
      toast(t(state.authMode === "register" ? "auth.created" : "auth.welcome", { name }));
      if (state.lastRequest) {
        submitScreening(state.lastRequest.endpoint, { ...state.lastRequest.payload, model: state.lastRequest.payload.model }, { silent: true }).catch(() => {});
      }
    } catch (err) {
      showAuthError(err.message);
    } finally {
      btn.disabled = false;
      $(".spinner", btn).classList.add("hidden");
    }
  }

  function showAuthError(message) {
    const el = $("#authError");
    el.textContent = message || "";
    el.classList.toggle("hidden", !message);
  }

  function signOut() {
    state.token = null;
    state.user = null;
    localStorage.removeItem(TOKEN_KEY);
    updateAccountUI();
    closeHistory();
    toast(t("auth.signedOut"));
  }

  /* ── History ──────────────────────────────────────────────────────────── */
  async function openHistory() {
    if (!state.user) { openAuth(); return; }
    $("#historyModal").classList.remove("hidden");
    document.body.style.overflow = "hidden";
    await loadHistory();
  }

  function closeHistory() {
    $("#historyModal").classList.add("hidden");
    document.body.style.overflow = "";
  }

  async function loadHistory() {
    const list = $("#historyList");
    list.innerHTML = `<p class="muted small">${escapeHtml(t("history.loading"))}</p>`;
    try {
      const data = await fetchJSON("/history?limit=50");
      $("#historySub").textContent = t("history.sub", { n: data.total });
      renderHistory(data.items || []);
    } catch (err) {
      list.innerHTML = `<p class="muted small">${escapeHtml(err.message)}</p>`;
    }
  }

  function renderHistory(items) {
    const list = $("#historyList");
    list.innerHTML = "";
    if (!items.length) {
      list.innerHTML = `<p class="muted small">${escapeHtml(t("history.empty"))}</p>`;
      return;
    }
    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "history-row";
      const dm = item.diabetes || {};
      const htn = item.hypertension || {};
      const dmLevel = String(dm.risk_level || "Low").toLowerCase();
      const htnLevel = String(htn.risk_level || "Low").toLowerCase();
      row.innerHTML = `
        <div class="history-main">
          <div class="history-date">${escapeHtml(fmtDateTime(item.created_at))}</div>
          <div class="history-tags">
            <span class="muted small">${escapeHtml(t(`history.mode.${item.mode}`) || item.mode)}</span>
            <span class="history-risk ${dmLevel}">${escapeHtml(t("history.dm"))} ${dm.probability != null ? fmtPct(dm.probability) : "—"}</span>
            <span class="history-risk ${htnLevel}">${escapeHtml(t("history.htn"))} ${htn.probability != null ? fmtPct(htn.probability) : "—"}</span>
          </div>
        </div>
        <div class="history-actions">
          <button class="btn btn-soft" type="button" data-view>${escapeHtml(t("history.view"))}</button>
          <button class="chip-x" type="button" data-delete aria-label="${escapeHtml(t("history.delete"))}">✕</button>
        </div>`;
      row.querySelector("[data-view]").addEventListener("click", () => viewHistory(item.id));
      row.querySelector("[data-delete]").addEventListener("click", () => deleteHistory(item.id));
      list.appendChild(row);
    });
  }

  async function viewHistory(id) {
    try {
      const detail = await fetchJSON(`/history/${id}`);
      if (detail.response) {
        state.lastResponse = detail.response;
        renderResults(detail.response);
      }
      closeHistory();
      toast(t("toast.screeningDone"));
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function deleteHistory(id) {
    try {
      await fetchJSON(`/history/${id}`, { method: "DELETE" });
      toast(t("history.deleted"));
      await loadHistory();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  init();
})();
