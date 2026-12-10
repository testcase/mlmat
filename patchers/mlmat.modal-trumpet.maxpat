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
   100.0,
   100.0,
   1257.0,
   1008.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat.modal trumpet test",
  "digest": "The brass lip valve on an open tube -- the bugle.",
  "boxes": [
   {
    "box": {
     "format": 6,
     "id": "obj-13",
     "maxclass": "flonum",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "",
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      195.0,
      383.0,
      50.0,
      22.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-11",
     "linecount": 2,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      333.0,
      455.0,
      50.0,
      35.0
     ],
     "text": "ex 1 stiff 1000."
    }
   },
   {
    "box": {
     "id": "obj-8",
     "linecount": 4,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      406.0,
      496.0,
      50.0,
      62.0
     ],
     "text": "ex 1 pressure 2.936034"
    }
   },
   {
    "box": {
     "id": "obj-4",
     "linecount": 3,
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      715.0,
      105.0,
      50.0,
      49.0
     ],
     "text": "pitch 281.570153"
    }
   },
   {
    "box": {
     "format": 6,
     "id": "obj-10",
     "maxclass": "flonum",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "",
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      111.0,
      267.0,
      50.0,
      22.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-7",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ],
     "patching_rect": [
      40.0,
      326.5,
      30.0,
      22.0
     ],
     "text": "*~ 1"
    }
   },
   {
    "box": {
     "fontface": 0,
     "fontname": "Arial",
     "fontsize": 12.0,
     "id": "obj-5",
     "maxclass": "number~",
     "mode": 2,
     "numinlets": 2,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "float"
     ],
     "patching_rect": [
      124.0,
      626.4,
      129.0,
      22.0
     ],
     "sig": 0.0
    }
   },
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
      129.0,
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
     "id": "obj-lb",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "patching_rect": [
      40.0,
      60.0,
      60.0,
      22.0
     ],
     "text": "loadbang"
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
      620.0,
      35.0
     ],
     "text": "mlmat.modal_decompose @structure tube @length 0.6 @radius 0.008 @sealed 0 @count 12 @damping 1 @dampbeta 1"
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
      815.0,
      22.0
     ],
     "text": "mlmat.modal~ 2 @gain 0.05 @exciters lips"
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
      710.0,
      219.0,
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
      753.0,
      224.0,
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
      500.0,
      400.0,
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
      1406.0,
      33.0
     ],
     "text": "The modal trumpet -- the brass lip valve on an open tube. The lips couple at the open pipe's pressure ANTINODE (position 0.5; the open pipe's ends are pressure nodes). LIP TENSION walks the harmonic series: the pipe's modes sit at 282, 562, 842, 1120 Hz -- set the lip frequency a little BELOW the mode you want (the pitch bends between your lip setting and the mode, sharper as you blow harder, exactly how a real horn lips into tune). MOUTH PRESSURE 1-3 kPa; the damping ratio 0.02-0.1 sets the lock's sharpness."
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s0",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      300.0,
      300.0,
      150.0,
      24.0
     ],
     "size": 1400.0
    }
   },
   {
    "box": {
     "id": "obj-m0",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      300.0,
      330.0,
      150.0,
      22.0
     ],
     "text": "ex 1 stiff $1"
    }
   },
   {
    "box": {
     "id": "obj-l0",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      296.0,
      362.0,
      172.0,
      33.0
     ],
     "text": "lip frequency (Hz) -- walk the series: try 240, 480, 720, 1000"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s1",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      470.0,
      300.0,
      150.0,
      24.0
     ],
     "size": 10.0
    }
   },
   {
    "box": {
     "id": "obj-m1",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      470.0,
      330.0,
      150.0,
      22.0
     ],
     "text": "ex 1 pressure $1"
    }
   },
   {
    "box": {
     "id": "obj-l1",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      470.0,
      355.0,
      122.0,
      33.0
     ],
     "text": "mouth pressure (kPa)"
    }
   },
   {
    "box": {
     "id": "obj-init-s",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      300.0,
      270.0,
      150.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "480"
    }
   },
   {
    "box": {
     "id": "obj-init-p",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      470.0,
      270.0,
      150.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "2."
    }
   },
   {
    "box": {
     "id": "obj-init-fan",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 4,
     "patching_rect": [
      40.0,
      82.0,
      90.0,
      22.0
     ],
     "outlettype": [
      "bang",
      "bang",
      "bang",
      "bang"
     ],
     "text": "t b b b b"
    }
   },
   {
    "box": {
     "id": "obj-init-s-pre",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      300.0,
      322.0,
      90.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "set $1"
    }
   },
   {
    "box": {
     "id": "obj-init-p-pre",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      570.0,
      322.0,
      90.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "set $1"
    }
   },
   {
    "box": {
     "id": "obj-exmigrate-state",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      100.0,
      40.0,
      400.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "ex 1 pos 0.5, ex 1 stiff 480, ex 1 pressure 2, ex 1 mass 0.1, ex 1 damp 0.03"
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
     "text": "pickup 1 pos 0.3 0.5, pickup 2 pos 0.7 0.5"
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
      "obj-5",
      0
     ],
     "source": [
      "obj-1",
      2
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-7",
      1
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
      "obj-m0",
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
      "obj-1",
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
      "obj-4",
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
      "obj-11",
      1
     ],
     "order": 0,
     "source": [
      "obj-m0",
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
     "order": 1,
     "source": [
      "obj-m0",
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
     "order": 0,
     "source": [
      "obj-m1",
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
     "order": 1,
     "source": [
      "obj-m1",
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
      "obj-m0",
      0
     ],
     "source": [
      "obj-s0",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m1",
      0
     ],
     "source": [
      "obj-s1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-init-fan",
      0
     ],
     "source": [
      "obj-lb",
      0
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
      "obj-init-fan",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-init-s",
      0
     ],
     "source": [
      "obj-init-fan",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-init-p",
      0
     ],
     "source": [
      "obj-init-fan",
      2
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-init-s-pre",
      0
     ],
     "source": [
      "obj-init-s",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-s0",
      1
     ],
     "source": [
      "obj-init-s-pre",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-init-p-pre",
      0
     ],
     "source": [
      "obj-init-p",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-s1",
      1
     ],
     "source": [
      "obj-init-p-pre",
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
      "obj-lb",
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
      "obj-pickmigrate-state",
      0
     ],
     "source": [
      "obj-lb",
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