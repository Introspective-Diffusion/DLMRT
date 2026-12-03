import PrefixReuse.Log
import Lean.Data.Json

/-!
`prefixcheck [--strict] FILE.jsonl...`: checks `DLMRT_DG_PREFIX_LOG` lines (`GemmaEngine._log`) with the verified
definitions of `PrefixReuse.Log` (`lineOk`, `chainOk`; the same `reusable`, `chunks`, `kept`, `recordSegs` the
theorems are about). Unverified glue: JSON parsing, the diagnostics, skipping exact consecutive duplicates (every
TP rank appends the same line), and the optional fixture keys `_expect` ("pass" / "fail") and `_note`.
Exit code 0 iff every line's verdict is its `_expect` (default "pass").
-/

open Lean PrefixReuse

def parseMode : String → Except String Mode
  | "off" => pure .off
  | "exact" => pure .exact
  | "extended" => pure .extended
  | m => throw s!"unknown mode {m}"

def parseKind : String → Except String Kind
  | "prefill" => pure .prefill
  | "commit" => pure .commit
  | "canvas" => pure .canvas
  | k => throw s!"unknown kind {k}"

def parseNats (j : Json) : Except String (List Nat) := do
  let a ← j.getArr?
  a.toList.mapM (·.getNat?)

def parseSeg (j : Json) : Except String Segment := do
  let start ← (← j.getObjVal? "start").getNat?
  let kind ← parseKind (← (← j.getObjVal? "kind").getStr?)
  let tokens ← parseNats (← j.getObjVal? "tokens")
  pure ⟨start, tokens, kind⟩

def parseChunk (j : Json) : Except String (Nat × Nat) := do
  match ← parseNats j with
  | [o, r] => pure (o, r)
  | _ => throw "a chunk is [offset, rows]"

def parseLine (j : Json) : Except String LogLine := do
  let mode ← parseMode (← (← j.getObjVal? "mode").getStr?)
  let block ← (← j.getObjVal? "block").getNat?
  let prompt ← parseNats (← j.getObjVal? "prompt")
  let reused ← (← j.getObjVal? "reused").getNat?
  let chunks ← (← (← j.getObjVal? "chunks").getArr?).toList.mapM parseChunk
  let before ← (← (← j.getObjVal? "before").getArr?).toList.mapM parseSeg
  let after ← (← (← j.getObjVal? "after").getArr?).toList.mapM parseSeg
  pure { mode, block, prompt, reused, chunks, before, after }

def modeStr : Mode → String
  | .off => "off" | .exact => "exact" | .extended => "extended"

def kindStr : Kind → String
  | .prefill => "prefill" | .commit => "commit" | .canvas => "canvas"

def segStr (s : Segment) : String :=
  let toks := if s.tokens.length ≤ 6 then s!"{s.tokens}" else s!"{s.tokens.take 3} … ({s.tokens.length} tokens)"
  s!"\{start {s.start}, {kindStr s.kind}, {toks}}"

def firstDiff : Nat → List Segment → List Segment → Option (Nat × Option Segment × Option Segment)
  | _, [], [] => none
  | i, a :: as, b :: bs => if a == b then firstDiff (i + 1) as bs else some (i, some a, some b)
  | i, a :: _, [] => some (i, some a, none)
  | i, [], b :: _ => some (i, none, some b)

def optSeg : Option Segment → String
  | some s => segStr s
  | none => "nothing"

/-- Why `lineOk strict l` fails (diagnostics only; the verdict is `lineOk`). -/
def reasons (strict : Bool) (l : LogLine) : List String := Id.run do
  let mut out : List String := []
  if l.block == 0 then out := out ++ ["block is 0"]
  if !wfB l.block 0 l.before then out := out ++ ["before does not tile [0, end) with segments of 1..block tokens"]
  if !keptOk l.before l.reused then
    out := out ++ [s!"kept(reused={l.reused}) does not end on a segment boundary"]
  let r := reusable l.block l.before l.prompt l.mode
  if !ruleOk l then
    if strict || !refOk l then
      if l.reused != r then out := out ++ [s!"reused {l.reused} != reusable(before, prompt, {modeStr l.mode}) = {r}"]
      if l.chunks != chunks l.block l.reused l.n then
        out := out ++ [s!"chunks {l.chunks} != chunks(reused={l.reused}, n={l.n}) = {chunks l.block l.reused l.n}"]
      if !strict && l.reused == 0 && !checkChunks l.block l.n l.chunks then
        out := out ++ ["not a reference line either: check_chunks rejects the chunks"]
  let cs := loggedCanvases l
  if cs.isEmpty then out := out ++ ["after lists no canvas"]
  if !cs.all (·.length == l.block) then out := out ++ ["a canvas does not have block tokens"]
  let expect := recordSegs l.block (kept l.before l.reused) l.prompt l.chunks cs
  match firstDiff 0 l.after expect with
  | some (i, a, b) => out := out ++ [s!"after[{i}] = {optSeg a}, record() gives {optSeg b}"]
  | none => pure ()
  if !recordOk l.block l.after cs then out := out ++ ["record()'s checks fail on after"]
  if out.isEmpty && !lineOk strict l then out := out ++ ["rejected"]
  return out

structure Item where
  file : String
  lineNo : Nat
  line : LogLine
  expect : String
  note : String

structure Stats where
  lines : Nat := 0
  pass : Nat := 0
  fail : Nat := 0
  dup : Nat := 0
  resets : Nat := 0
  rule : Nat := 0
  ref : Nat := 0
  reusing : Nat := 0
  reusedPositions : Nat := 0
  reusedCommits : Nat := 0
  mismatch : Nat := 0
  parseErrors : Nat := 0

def getStrD (j : Json) (k : String) (d : String) : String := ((j.getObjValAs? String k).toOption).getD d

def main (args : List String) : IO UInt32 := do
  let strict := args.contains "--strict"
  let files := args.filter (· != "--strict")
  if files.isEmpty then
    IO.eprintln "usage: prefixcheck [--strict] FILE.jsonl..."
    return 2
  let mut st : Stats := {}
  for f in files do
    let lines ← IO.FS.lines f
    let mut prev : Option LogLine := none
    let mut i := 0
    for raw in lines do
      i := i + 1
      if raw.trimAscii.isEmpty then continue
      match Json.parse raw with
      | .error e =>
        st := { st with parseErrors := st.parseErrors + 1, mismatch := st.mismatch + 1 }
        IO.println s!"{f}:{i} FAIL json: {e}"
      | .ok j =>
        let expect := getStrD j "_expect" "pass"
        let note := getStrD j "_note" ""
        match parseLine j with
        | .error e =>
          st := { st with parseErrors := st.parseErrors + 1 }
          let ok := expect == "fail"
          if !ok then st := { st with mismatch := st.mismatch + 1 }
          IO.println s!"{f}:{i} FAIL parse: {e}{if ok then "" else "  [UNEXPECTED]"} {note}"
        | .ok l =>
          if prev == some l then
            st := { st with dup := st.dup + 1 }
            continue
          st := { st with lines := st.lines + 1 }
          let mut why := reasons strict l
          if !lineOk strict l && why.isEmpty then why := ["rejected"]
          match prev with
          | some p =>
            if !chainOk p l then
              why := why ++ ["chain: before != the previous line's after (and is not empty)"]
            else if l.before.isEmpty && !p.after.isEmpty then
              st := { st with resets := st.resets + 1 }
          | none => if !l.before.isEmpty then why := why ++ ["first line of the file: before is not empty (invariant assumed)"]
          let ok := why.isEmpty
          let cls := if ruleOk l then "rule" else if refOk l then "ref" else "-"
          if ok then
            st := { st with pass := st.pass + 1 }
            if cls == "rule" then st := { st with rule := st.rule + 1 } else st := { st with ref := st.ref + 1 }
            if l.reused > 0 then
              let k := kept l.before l.reused
              st := { st with reusing := st.reusing + 1, reusedPositions := st.reusedPositions + l.reused,
                              reusedCommits := st.reusedCommits + (k.filter (·.kind == .commit)).length }
          else st := { st with fail := st.fail + 1 }
          let verdict := if ok then "pass" else "fail"
          let agrees := verdict == expect
          if !agrees then st := { st with mismatch := st.mismatch + 1 }
          let kept := (kept l.before l.reused)
          IO.println (s!"{f}:{i} {verdict.toUpper} {cls} mode={modeStr l.mode} block={l.block} n={l.n} " ++
            s!"reused={l.reused} kept={kept.length} chunks={l.chunks.length} canvases={(loggedCanvases l).length}" ++
            (if why.isEmpty then "" else " | " ++ "; ".intercalate why) ++
            (if agrees then "" else s!"  [UNEXPECTED: expected {expect}]") ++
            (if note.isEmpty then "" else s!"  # {note}"))
          prev := some l
  IO.println (s!"\{\"lines\": {st.lines}, \"pass\": {st.pass}, \"fail\": {st.fail}, \"rule\": {st.rule}, " ++
    s!"\"ref\": {st.ref}, \"reusing\": {st.reusing}, \"reused_positions\": {st.reusedPositions}, " ++
    s!"\"reused_commits\": {st.reusedCommits}, \"resets\": {st.resets}, \"duplicates_skipped\": {st.dup}, " ++
    s!"\"parse_errors\": {st.parseErrors}, \"unexpected\": {st.mismatch}, \"strict\": {strict}}")
  return if st.mismatch == 0 then 0 else 1
