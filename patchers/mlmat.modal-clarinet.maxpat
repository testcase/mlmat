{
 "patcher": {
  "fileversion": 1,
  "appversion": {
   "major": 9,
   "minor": 2,
   "revision": 1,
   "architecture": "x64",
   "modernui": 1
  },
  "classnamespace": "box",
  "rect": [
   38.0,
   441.0,
   1100.0,
   800.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat.modal clarinet test",
  "digest": "A reed-driven stopped tube -- the clarinet.",
  "boxes": [
   {
    "box": {
     "fontface": 0,
     "fontname": "Arial",
     "fontsize": 12.0,
     "id": "obj-3",
     "maxclass": "number~",
     "mode": 2,
     "numinlets": 2,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "float"
     ],
     "patching_rect": [
      112.0,
      564.0,
      56.0,
      22.0
     ],
     "sig": 0.0
    }
   },
   {
    "box": {
     "id": "obj-1",
     "maxclass": "newobj",
     "numinlets": 3,
     "numoutlets": 5,
     "outlettype": [
      "signal",
      "signal",
      "signal",
      "signal",
      "list"
     ],
     "patching_rect": [
      141.0,
      493.0,
      149.0,
      22.0
     ],
     "saved_object_attributes": {
      "notebase": 0,
      "notelist": [
       100,
       200,
       300,
       400,
       500,
       600,
       700,
       800,
       900,
       1000,
       1100
      ],
      "pitchdetection": 1,
      "retune": 1,
      "use_16bit": [
       0
      ]
     },
     "text": "retune~ @pitchdetection 1"
    }
   },
   {
    "box": {
     "id": "obj-8",
     "linecount": 3,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      604.0,
      208.0,
      50.0,
      49.0
     ],
     "text": "pitch 141.942202"
    }
   },
   {
    "box": {
     "format": 6,
     "id": "obj-4",
     "maxclass": "flonum",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "",
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      811.0,
      168.0,
      50.0,
      22.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-2",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      78.0,
      53.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-lbl",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      40.0,
      20.0,
      1176.0,
      33.0
     ],
     "text": "The modal clarinet -- a reed valve self-oscillating against the stopped tube (Worman's model). The mouthpiece is the sealed end (position 1), where the pressure antinode is. Blow: below ~3 kPa only a faint breath noise, 3-8 kPa plays the tube's own odd harmonics at 142 Hz. Past 8 (the closing pressure) an established tone flutters on -- the reed seated part-cycle, the beat regime -- until the mouth pressure passes the closing pressure plus the tone's own swing (the quieter twelfth chokes sooner); from rest past 8 it is silent. The register key damps the fundamental's antinode so the reed overblows a twelfth."
    }
   },
   {
    "box": {
     "id": "obj-dec",
     "linecount": 2,
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      40.0,
      100.0,
      560.0,
      35.0
     ],
     "text": "mlmat.modal_decompose @structure tube @length 0.6 @radius 0.008 @sealed 1 @count 12 @damping 1 @dampbeta 1"
    }
   },
   {
    "box": {
     "id": "obj-modal",
     "maxclass": "newobj",
     "numinlets": 3,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "signal"
     ],
     "patching_rect": [
      40.0,
      160.0,
      732.0,
      22.0
     ],
     "text": "mlmat.modal~ 2 @pickpos 0.25 @pickpos2 0.75 @gain 0.005 @ex1type reed @ex1pos 0.98 @ex1stiff 8 @ex1pressure 0 @ex1mass 0"
    }
   },
   {
    "box": {
     "id": "obj-gainl",
     "maxclass": "gain~",
     "multichannelvariant": 0,
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      315.0,
      420.0,
      22.0,
      140.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-gainr",
     "maxclass": "gain~",
     "multichannelvariant": 0,
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      435.0,
      420.0,
      22.0,
      140.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-dac",
     "maxclass": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "patching_rect": [
      288.5,
      582.0,
      45.0,
      45.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-l-mouth",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      700.0,
      70.0,
      246.0,
      33.0
     ],
     "text": "mouth pressure (kPa): 0 silent, ~3 speaks, past 8 (the reed's closing pressure) it chokes"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s-mouth",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      700.0,
      110.0,
      160.0,
      24.0
     ],
     "size": 10.0
    }
   },
   {
    "box": {
     "id": "obj-m-mouth",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      700.0,
      140.0,
      160.0,
      22.0
     ],
     "text": "ex1pressure $1"
    }
   },
   {
    "box": {
     "id": "obj-l-reg",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      700.0,
      200.0,
      360.0,
      33.0
     ],
     "text": "register key -- touches the bore at 2/3 (the 3rd harmonic's node, the fundamental's antinode), so the reed overblows a twelfth"
    }
   },
   {
    "box": {
     "id": "obj-t-reg",
     "maxclass": "toggle",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "int"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      700.0,
      240.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-sel",
     "maxclass": "newobj",
     "numinlets": 3,
     "numoutlets": 3,
     "outlettype": [
      "bang",
      "bang",
      ""
     ],
     "patching_rect": [
      732.0,
      240.0,
      55.0,
      22.0
     ],
     "text": "sel 1 0"
    }
   },
   {
    "box": {
     "id": "obj-m-regon",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      794.0,
      240.0,
      180.0,
      22.0
     ],
     "text": "touchpos 0.66, touchdepth 80"
    }
   },
   {
    "box": {
     "id": "obj-m-regoff",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      794.0,
      270.0,
      180.0,
      22.0
     ],
     "text": "touchdepth 0"
    }
   },
   {
    "box": {
     "attr": "gain",
     "id": "obj-6",
     "maxclass": "attrui",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      266.0,
      285.0,
      150.0,
      22.0
     ]
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "destination": [
      "obj-3",
      0
     ],
     "source": [
      "obj-1",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dec",
      0
     ],
     "source": [
      "obj-2",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-6",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-8",
      1
     ],
     "source": [
      "obj-dec",
      2
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      2
     ],
     "source": [
      "obj-dec",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      1
     ],
     "source": [
      "obj-dec",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dac",
      0
     ],
     "source": [
      "obj-gainl",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dac",
      1
     ],
     "source": [
      "obj-gainr",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-m-mouth",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-m-regoff",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-m-regon",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-1",
      0
     ],
     "order": 1,
     "source": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gainl",
      0
     ],
     "order": 0,
     "source": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gainr",
      0
     ],
     "source": [
      "obj-modal",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-4",
      0
     ],
     "order": 0,
     "source": [
      "obj-s-mouth",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-mouth",
      0
     ],
     "order": 1,
     "source": [
      "obj-s-mouth",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-regoff",
      0
     ],
     "source": [
      "obj-sel",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-regon",
      0
     ],
     "source": [
      "obj-sel",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-sel",
      0
     ],
     "source": [
      "obj-t-reg",
      0
     ]
    }
   }
  ],
  "autosave": 0
 }
}