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
   665.0,
   422.0,
   1100.0,
   800.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat.modal disturb test",
  "digest": "A plucked string rattling between barriers.",
  "boxes": [
   {
    "box": {
     "id": "obj-bang",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      40.0,
      60.0,
      24.0,
      24.0
     ]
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
     "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @inertia 0.049 @count 24 @damping 0.15 @dampbeta 0.3"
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
      "anything"
     ],
     "patching_rect": [
      40.0,
      160.0,
      560.0,
      22.0
     ],
     "text": "mlmat.modal~ 200 @exciters disturb2"
    }
   },
   {
    "box": {
     "id": "obj-dac",
     "maxclass": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "patching_rect": [
      500.0,
      620.0,
      45.0,
      45.0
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
      700.0,
      33.0
     ],
     "text": "The buzz: a plucked string swinging between two barriers at +/- ex1dist off its rest plane -- the sitar/tanpura jawari in steady state. A wider gap lets the string ring free before the rattle starts."
    }
   },
   {
    "box": {
     "id": "obj-gain",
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
      300.0,
      520.0,
      22.0,
      140.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-eb0",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      40.0,
      230.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-em0",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      76.0,
      230.0,
      150.0,
      22.0
     ],
     "text": "pluck 0.66 0.003"
    }
   },
   {
    "box": {
     "id": "obj-eb1",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      40.0,
      264.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-em1",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      76.0,
      264.0,
      150.0,
      22.0
     ],
     "text": "pluck 0.66 0.008"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s-ex1dist",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      300.0,
      230.0,
      160.0,
      24.0
     ],
     "size": 5.0
    }
   },
   {
    "box": {
     "id": "obj-m-ex1dist",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      300.0,
      260.0,
      160.0,
      22.0
     ],
     "text": "ex 1 dist $1"
    }
   },
   {
    "box": {
     "id": "obj-l-dist",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      300.0,
      210.0,
      160.0,
      20.0
     ],
     "text": "barrier gap (m)"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s-ex1pos",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      500.0,
      230.0,
      160.0,
      24.0
     ],
     "size": 1.0
    }
   },
   {
    "box": {
     "id": "obj-m-ex1pos",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      500.0,
      260.0,
      160.0,
      22.0
     ],
     "text": "ex 1 pos $1"
    }
   },
   {
    "box": {
     "id": "obj-l-pos3",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      500.0,
      210.0,
      160.0,
      20.0
     ],
     "text": "barrier position"
    }
   },
   {
    "box": {
     "id": "obj-exmigrate-lb",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "patching_rect": [
      40.0,
      40.0,
      60.0,
      22.0
     ],
     "text": "loadbang"
    }
   },
   {
    "box": {
     "id": "obj-exmigrate-state",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      100.0,
      40.0,
      400.0,
      22.0
     ],
     "text": "ex 1 dist 0.5, ex 1 stiff 50, ex 1 damp 2, ex 1 pos 0.3"
    }
   },
   {
    "box": {
     "id": "obj-pickmigrate-state",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      520.0,
      20.0,
      400.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "pickup 1 pos 0.05 0.5"
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "destination": [
      "obj-dec",
      0
     ],
     "source": [
      "obj-bang",
      0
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
      "obj-em0",
      0
     ],
     "source": [
      "obj-eb0",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-em1",
      0
     ],
     "source": [
      "obj-eb1",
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
      "obj-em0",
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
      "obj-em1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-exmigrate-state",
      0
     ],
     "source": [
      "obj-exmigrate-lb",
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
      "obj-exmigrate-state",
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
     "order": 0,
     "source": [
      "obj-gain",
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
     "order": 1,
     "source": [
      "obj-gain",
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
      "obj-m-ex1dist",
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
      "obj-m-ex1pos",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gain",
      0
     ],
     "source": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-ex1dist",
      0
     ],
     "source": [
      "obj-s-ex1dist",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-ex1pos",
      0
     ],
     "source": [
      "obj-s-ex1pos",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-pickmigrate-state",
      0
     ],
     "source": [
      "obj-exmigrate-lb",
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
      "obj-pickmigrate-state",
      0
     ]
    }
   }
  ],
  "autosave": 0
 }
}