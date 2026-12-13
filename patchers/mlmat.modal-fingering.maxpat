{
 "patcher": {
  "fileversion": 1,
  "appversion": {
   "major": 9,
   "minor": 2,
   "revision": 2,
   "architecture": "x64",
   "modernui": 1
  },
  "classnamespace": "box",
  "rect": [
   34.0,
   316.0,
   1131.0,
   1090.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "The fingering matrix: a jit.matrix as the whole woodwind fingering -- drawn, preset, or automated.",
  "digest": "The drawable, automatable tone-hole fingering via the fingering message.",
  "boxes": [
   {
    "box": {
     "id": "obj-0",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      22.0,
      22.0,
      640.0,
      110.0
     ],
     "text": "The fingering matrix -- the drawable, automatable woodwind fingering. jit.matrix finger (1 plane, 32 cells, one row) is the openness scan along the tube: index 0 = the open end (bell), the last cell = the mouthpiece, values 0 (closed) to 1 (fully open). Draw it with the multislider, click the preset holes, or write the matrix from anything (jit.gen, jit.expr, another matrix) -- any write auto-loads the fingering and the note glides while held. dumpholes reads the current fingering back."
    }
   },
   {
    "box": {
     "maxclass": "loadbang",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      22.0,
      620.0,
      20.0,
      20.0
     ],
     "id": "obj-1"
    }
   },
   {
    "box": {
     "id": "obj-2",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      60.0,
      620.0,
      46.0,
      22.0
     ],
     "text": "t b b b"
    }
   },
   {
    "box": {
     "id": "obj-3",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      22.0,
      150.0,
      460.0,
      22.0
     ],
     "text": "mlmat.modal_decompose @structure tube @length 0.6 @radius 0.008 @sealed 1 @count 12 @damping 1 @dampbeta 1"
    }
   },
   {
    "box": {
     "id": "obj-4",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      22.0,
      210.0,
      240.0,
      22.0
     ],
     "text": "mlmat.modal~ 1 @gain 1 @exciters reed"
    }
   },
   {
    "box": {
     "id": "obj-5",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      520.0,
      150.0,
      280.0,
      22.0
     ],
     "text": "ex 1 pos 0.98, ex 1 stiff 8, ex 1 mass 0, ex 1 pressure 3"
    }
   },
   {
    "box": {
     "id": "obj-6",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      520.0,
      180.0,
      150.0,
      22.0
     ],
     "text": "pickup 1 pos 0.25 0.5"
    }
   },
   {
    "box": {
     "id": "obj-7",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      22.0,
      320.0,
      170.0,
      22.0
     ],
     "text": "jit.matrix finger 1 float32 32 1"
    }
   },
   {
    "box": {
     "id": "obj-8",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      560.0,
      620.0,
      110.0,
      22.0
     ],
     "text": "fingering finger"
    }
   },
   {
    "box": {
     "maxclass": "multislider",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      360.0,
      320.0,
      250.0,
      190.0
     ],
     "id": "obj-9",
     "range": [
      0.0,
      1.0
     ],
     "setstyle": 0,
     "slidercolor": [
      0.53,
      0.75,
      0.88,
      1.0
     ],
     "varname": "editor"
    }
   },
   {
    "box": {
     "id": "obj-10",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      630.0,
      320.0,
      42.0,
      22.0
     ],
     "text": "t b l"
    }
   },
   {
    "box": {
     "id": "obj-11",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      630.0,
      350.0,
      110.0,
      22.0
     ],
     "text": "jit.fill finger 0"
    }
   },
   {
    "box": {
     "id": "obj-12",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      360.0,
      515.0,
      340.0,
      34.0
     ],
     "text": "draw: the multislider writes the matrix (jit.fill) and the bang loads it -- every edit re-solves and the note glides"
    }
   },
   {
    "box": {
     "id": "obj-13",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      22.0,
      380.0,
      52.0,
      22.0
     ],
     "text": "clear"
    }
   },
   {
    "box": {
     "id": "obj-14",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      84.0,
      380.0,
      152.0,
      22.0
     ],
     "text": "clear, setcell 6 0 val 1, bang"
    }
   },
   {
    "box": {
     "id": "obj-15",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      244.0,
      380.0,
      152.0,
      22.0
     ],
     "text": "clear, setcell 9 0 val 1, bang"
    }
   },
   {
    "box": {
     "id": "obj-16",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      404.0,
      380.0,
      152.0,
      22.0
     ],
     "text": "clear, setcell 12 0 val 1, bang"
    }
   },
   {
    "box": {
     "id": "obj-17",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      84.0,
      410.0,
      152.0,
      22.0
     ],
     "text": "clear, setcell 16 0 val 1, bang"
    }
   },
   {
    "box": {
     "id": "obj-18",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      244.0,
      410.0,
      152.0,
      22.0
     ],
     "text": "clear, setcell 19 0 val 1, bang"
    }
   },
   {
    "box": {
     "id": "obj-19",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      404.0,
      410.0,
      152.0,
      22.0
     ],
     "text": "clear, setcell 22 0 val 1, bang"
    }
   },
   {
    "box": {
     "id": "obj-20",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      84.0,
      442.0,
      500.0,
      34.0
     ],
     "text": "preset holes, low to high: all closed (the fundamental), then the hole at cell 6 (pos ~0.2), 9, 12, 16, 19, 22 (~0.7). the first open hole from the mouthpiece sets the pitch"
    }
   },
   {
    "box": {
     "id": "obj-21",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      22.0,
      500.0,
      82.0,
      22.0
     ],
     "text": "getholes"
    }
   },
   {
    "box": {
     "id": "obj-22",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      120.0,
      500.0,
      60.0,
      22.0
     ],
     "text": "print"
    }
   },
   {
    "box": {
     "id": "obj-23",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      190.0,
      497.0,
      430.0,
      34.0
     ],
     "text": "getholes: the current fingering out the dumpout as ONE dictionary (holes dictionary plus its registered name -- route through coll to store, send it back to recall)"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-24",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      520.0,
      210.0,
      170.0,
      22.0
     ],
     "size": 10.0,
     "varname": "pressure"
    }
   },
   {
    "box": {
     "id": "obj-25",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      520.0,
      240.0,
      120.0,
      22.0
     ],
     "text": "ex 1 pressure $1"
    }
   },
   {
    "box": {
     "id": "obj-26",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      700.0,
      210.0,
      120.0,
      66.0
     ],
     "text": "mouth pressure kPa: 0 silent, ~3 speaks, past 8 (stiff, the closing pressure) it seats dead"
    }
   },
   {
    "box": {
     "id": "obj-27",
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
      22.0,
      260.0,
      60.0,
      40.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-28",
     "maxclass": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "patching_rect": [
      100.0,
      260.0,
      45.0,
      45.0
     ]
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "destination": [
      "obj-2",
      0
     ],
     "source": [
      "obj-1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-3",
      0
     ],
     "source": [
      "obj-2",
      2
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-5",
      0
     ],
     "source": [
      "obj-2",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-6",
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
      "obj-4",
      1
     ],
     "source": [
      "obj-3",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-4",
      2
     ],
     "source": [
      "obj-3",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-22",
      0
     ],
     "source": [
      "obj-3",
      2
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-4",
      0
     ],
     "source": [
      "obj-5",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-4",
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
      "obj-3",
      0
     ],
     "source": [
      "obj-8",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-3",
      0
     ],
     "source": [
      "obj-21",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-10",
      0
     ],
     "source": [
      "obj-9",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-11",
      0
     ],
     "source": [
      "obj-10",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-8",
      0
     ],
     "source": [
      "obj-10",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-8",
      0
     ],
     "source": [
      "obj-7",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      0
     ],
     "source": [
      "obj-13",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      0
     ],
     "source": [
      "obj-14",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      0
     ],
     "source": [
      "obj-15",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      0
     ],
     "source": [
      "obj-16",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      0
     ],
     "source": [
      "obj-17",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      0
     ],
     "source": [
      "obj-18",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      0
     ],
     "source": [
      "obj-19",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-25",
      0
     ],
     "source": [
      "obj-24",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-4",
      0
     ],
     "source": [
      "obj-25",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-27",
      0
     ],
     "source": [
      "obj-4",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-28",
      0
     ],
     "source": [
      "obj-27",
      0
     ]
    }
   }
  ],
  "autosave": 0,
  "title": "mlmat.modal-fingering"
 }
}
