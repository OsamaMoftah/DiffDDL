// Written by benchmarks/cuad.py. Do not edit by hand.
window.DIFFDDL = {
 "facts": [
  {
   "id": "shall_not",
   "pattern": "\\b(shall|will|may|must|can) not\\b|\\bcannot\\b"
  },
  {
   "id": "shall",
   "pattern": "\\b(shall|will|must)\\b(?! not)"
  },
  {
   "id": "may",
   "pattern": "\\bmay\\b(?! not)"
  },
  {
   "id": "agrees_not",
   "pattern": "\\bagrees? (that it (shall|will) )?not\\b"
  },
  {
   "id": "agrees_to",
   "pattern": "\\bagrees? to\\b"
  },
  {
   "id": "neither_nor",
   "pattern": "\\bneither\\b|\\bnor\\b"
  },
  {
   "id": "no_party",
   "pattern": "\\bno (party|right|person)\\b"
  },
  {
   "id": "without_consent",
   "pattern": "\\bwithout\\b.{0,60}\\b(consent|approval)\\b"
  },
  {
   "id": "right_to",
   "pattern": "\\brights? to\\b"
  },
  {
   "id": "entitled",
   "pattern": "\\bentitled\\b"
  },
  {
   "id": "hereby_grants",
   "pattern": "\\bgrants?\\b"
  },
  {
   "id": "license",
   "pattern": "\\blicen[sc]e"
  },
  {
   "id": "sole_discretion",
   "pattern": "\\bdiscretion\\b"
  },
  {
   "id": "for_any_reason",
   "pattern": "\\b(any|no) reason\\b|\\bwithout cause\\b|\\bconvenience\\b"
  },
  {
   "id": "terminate",
   "pattern": "\\bterminat"
  },
  {
   "id": "written_notice",
   "pattern": "\\bnotice\\b"
  },
  {
   "id": "days",
   "pattern": "\\bdays\\b"
  },
  {
   "id": "audit",
   "pattern": "\\baudit|\\binspect"
  },
  {
   "id": "records",
   "pattern": "\\brecords\\b|\\bbooks\\b"
  },
  {
   "id": "pay",
   "pattern": "\\bpay(s|ments?|able)?\\b"
  },
  {
   "id": "royalty",
   "pattern": "\\broyalt"
  },
  {
   "id": "percent",
   "pattern": "%|\\bpercent"
  },
  {
   "id": "minimum",
   "pattern": "\\bminimum\\b|\\bat least\\b"
  },
  {
   "id": "purchase",
   "pattern": "\\bpurchase|\\border"
  },
  {
   "id": "insurance",
   "pattern": "\\binsur"
  },
  {
   "id": "maintain",
   "pattern": "\\bmaintain"
  },
  {
   "id": "assign",
   "pattern": "\\bassign"
  },
  {
   "id": "transfer",
   "pattern": "\\btransfer"
  },
  {
   "id": "sublicense",
   "pattern": "\\bsublicens"
  },
  {
   "id": "non_transferable",
   "pattern": "\\bnon-?\\s?transferable\\b"
  },
  {
   "id": "exclusive",
   "pattern": "\\bexclusive\\b"
  },
  {
   "id": "perpetual",
   "pattern": "\\bperpetual\\b|\\birrevocabl"
  },
  {
   "id": "compete",
   "pattern": "\\bcompet"
  },
  {
   "id": "solicit",
   "pattern": "\\bsolicit|\\bhire\\b"
  },
  {
   "id": "employees",
   "pattern": "\\bemployees?\\b"
  },
  {
   "id": "challenge",
   "pattern": "\\bchallenge|\\bcontest|\\bsue\\b"
  },
  {
   "id": "disparage",
   "pattern": "\\bdisparag|\\breputation|\\bgoodwill\\b"
  },
  {
   "id": "title_interest",
   "pattern": "\\btitle\\b|\\binterest\\b"
  },
  {
   "id": "void",
   "pattern": "\\bvoid\\b"
  },
  {
   "id": "after_expiration",
   "pattern": "\\b(after|following|upon)\\b.{0,40}\\b(terminat|expir)"
  }
 ],
 "rules": [
  {
   "norm": "PERMISSION",
   "strength": 10.663049697875977,
   "bias": -3.0,
   "facts": {
    "audit": 3.3374247550964355,
    "for_any_reason": 1.6981147527694702,
    "license": 1.334055781364441,
    "perpetual": 0.9803661704063416,
    "hereby_grants": 0.8599327802658081,
    "exclusive": 0.4372127652168274
   }
  },
  {
   "norm": "OBLIGATION",
   "strength": 7.0423054695129395,
   "bias": -3.0,
   "facts": {
    "insurance": 5.008511066436768,
    "solicit": 2.5530221462249756,
    "shall": 2.373349189758301,
    "agrees_to": 2.1942875385284424,
    "pay": 2.0605616569519043,
    "may": 0.6609001159667969
   }
  },
  {
   "norm": "PROHIBITION",
   "strength": 5.819333553314209,
   "bias": -3.0,
   "facts": {
    "assign": 4.716842174530029,
    "license": 3.3556365966796875,
    "disparage": 2.871906042098999,
    "shall": 2.2566235065460205,
    "may": 0.8579070568084717,
    "terminate": -0.3241671621799469
   }
  },
  {
   "norm": "PERMISSION",
   "strength": 6.607290744781494,
   "bias": -3.0,
   "facts": {
    "records": 2.299938440322876,
    "shall": 2.014819622039795,
    "minimum": 1.4895119667053223,
    "maintain": -1.3939000368118286,
    "may": 1.0999093055725098,
    "shall_not": 1.015525460243225
   }
  },
  {
   "norm": "OBLIGATION",
   "strength": 6.96297550201416,
   "bias": -3.0,
   "facts": {
    "minimum": 4.567283630371094,
    "percent": 3.24847412109375,
    "audit": -3.207113265991211,
    "title_interest": 2.5825610160827637,
    "disparage": 2.2139816284179688,
    "days": 1.8569402694702148
   }
  },
  {
   "norm": "PROHIBITION",
   "strength": 6.827414512634277,
   "bias": -3.0,
   "facts": {
    "assign": 6.078039646148682,
    "challenge": 5.095736026763916,
    "solicit": 3.6350607872009277,
    "disparage": 3.1008336544036865,
    "title_interest": 2.7184011936187744,
    "after_expiration": 0.6400027275085449
   }
  },
  {
   "norm": "PERMISSION",
   "strength": 6.038871765136719,
   "bias": -3.0,
   "facts": {
    "assign": 5.623186111450195,
    "written_notice": 2.557939291000366,
    "shall": 2.5063672065734863,
    "sole_discretion": 1.7654435634613037,
    "right_to": 1.5209362506866455,
    "days": 1.249069333076477
   }
  },
  {
   "norm": "OBLIGATION",
   "strength": 6.5131354331970215,
   "bias": -3.0,
   "facts": {
    "assign": 4.398325443267822,
    "shall": 2.789489507675171,
    "license": 2.6630072593688965,
    "purchase": 1.8377503156661987,
    "shall_not": 1.1579182147979736,
    "royalty": 1.053551435470581
   }
  },
  {
   "norm": "PROHIBITION",
   "strength": 6.593513011932373,
   "bias": -3.0,
   "facts": {
    "void": 4.171023845672607,
    "compete": 3.8280222415924072,
    "shall_not": 2.9795801639556885,
    "neither_nor": 2.9063117504119873,
    "agrees_not": 2.191431760787964,
    "employees": 1.7281910181045532
   }
  },
  {
   "norm": "PERMISSION",
   "strength": 4.929106712341309,
   "bias": -3.0,
   "facts": {
    "records": 4.787868499755859,
    "license": 4.046839714050293,
    "assign": 3.015063524246216,
    "hereby_grants": 2.7639830112457275,
    "terminate": 2.685488224029541,
    "pay": 2.684481620788574
   }
  },
  {
   "norm": "OBLIGATION",
   "strength": 9.693465232849121,
   "bias": -3.0,
   "facts": {
    "assign": 3.3196611404418945,
    "minimum": -2.631725788116455,
    "records": 2.2344675064086914,
    "terminate": 2.152895927429199,
    "without_consent": -1.3607144355773926,
    "after_expiration": 0.9127641916275024
   }
  },
  {
   "norm": "PROHIBITION",
   "strength": 6.040571212768555,
   "bias": -3.0,
   "facts": {
    "no_party": 2.9731404781341553,
    "terminate": 2.381387233734131,
    "without_consent": 2.2340879440307617,
    "shall": 2.0659148693084717,
    "hereby_grants": 1.9508674144744873,
    "pay": 1.693772792816162
   }
  }
 ],
 "accuracy": {
  "Always the commonest type": 0.4284,
  "Fixed keyword rules": 0.681,
  "DiffDDL": 0.8436,
  "Logistic regression, same facts": 0.8548,
  "Logistic regression, full text": 0.9029
 }
};
